#define NOMINMAX
#include <windows.h>
#include <dxgi1_6.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <cuda.h>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <stdexcept>
using Microsoft::WRL::ComPtr;
using R = ComPtr<ID3D12Resource>;
using CL = ID3D12GraphicsCommandList;
#define DX(x)                                                                                         \
    do {                                                                                              \
        HRESULT hr_ = (x);                                                                            \
        if (FAILED(hr_)) {                                                                            \
            fprintf(stderr, "%s:%d %s %08x\n", __FILE__, __LINE__, #x, (unsigned)hr_);                \
            throw 1;                                                                                  \
        }                                                                                             \
    } while (0)
#define CU(x)                                                                                         \
    do {                                                                                              \
        auto cu_ = (x);                                                                               \
        if (cu_) {                                                                                    \
            const char *s = "";                                                                       \
            cuGetErrorString(cu_, &s);                                                                \
            fprintf(stderr, "CUDA %d %s %s\n", __LINE__, #x, s);                                      \
            throw 2;                                                                                  \
        }                                                                                             \
    } while (0)
#define API extern "C" __declspec(dllexport) int
constexpr int W = 1920, H = 1080, P = W * H;
constexpr auto UAV = D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               READ = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
               RT = D3D12_RESOURCE_STATE_RENDER_TARGET, DS = D3D12_RESOURCE_STATE_DEPTH_WRITE;
ComPtr<ID3D12Device> dev;
ComPtr<ID3D12CommandQueue> queue;
ComPtr<IDXGISwapChain4> swap;
ComPtr<ID3D12Fence> fence;
ComPtr<ID3D12QueryHeap> stamps;
ComPtr<ID3D12RootSignature> root;
ComPtr<ID3D12PipelineState> pipeline[3], shade;
R clockbuf;
UINT64 seq = 0, hz;
HWND wnd;
CUexternalSemaphore sem;
struct Shared {
    R res;
    CUexternalMemory import;
    CUdeviceptr ptr;
    void init(size_t bytes, bool write) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width = bytes;
        d.Height = d.MipLevels = d.DepthOrArraySize = d.SampleDesc.Count = 1;
        d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (write)
            d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        DX(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_SHARED, &d, D3D12_RESOURCE_STATE_COMMON,
                                        nullptr, IID_PPV_ARGS(&res)));
        HANDLE shared;
        DX(dev->CreateSharedHandle(res.Get(), nullptr, GENERIC_ALL, nullptr, &shared));
        CUDA_EXTERNAL_MEMORY_HANDLE_DESC m{};
        m.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE;
        m.handle.win32.handle = shared;
        m.size = dev->GetResourceAllocationInfo(0, 1, &d).SizeInBytes;
        m.flags = CUDA_EXTERNAL_MEMORY_DEDICATED;
        auto err = cuImportExternalMemory(&import, &m);
        CloseHandle(shared);
        CU(err);
        CUDA_EXTERNAL_MEMORY_BUFFER_DESC v{};
        v.size = bytes;
        CU(cuExternalMemoryGetMappedBuffer(&ptr, import, &v));
    }
    void close() {
        if (ptr)
            cuMemFree(ptr);
        if (import)
            cuDestroyExternalMemory(import);
        res.Reset();
    }
} geo, display;
struct Cmd {
    ComPtr<ID3D12CommandAllocator> a;
    ComPtr<CL> l;
    CL *start() {
        if (!a) {
            DX(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)));
            DX(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a.Get(), nullptr,
                                      IID_PPV_ARGS(&l)));
        } else {
            DX(a->Reset());
            DX(l->Reset(a.Get(), nullptr));
        }
        return l.Get();
    }
    void run() {
        DX(l->Close());
        ID3D12CommandList *list[] = {l.Get()};
        queue->ExecuteCommandLists(1, list);
    }
} draw, present[4];
void sync() {
    DX(queue->Signal(fence.Get(), ++seq));
    DX(fence->SetEventOnCompletion(seq, nullptr));
    DX(dev->GetDeviceRemovedReason());
}
void barrier(CL *l, ID3D12Resource *r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER b{};
    b.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
    l->ResourceBarrier(1, &b);
}
void ts(CL *l, int i) { l->EndQuery(stamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, i); }
#include "raster.hpp"
Shared inputFrame;
API setup(CUdeviceptr *addresses, const Vertex *v, int count, const unsigned *indices, int n,
          const float *light, int window) try {
    CUdevice gpu;
    CU(cuCtxGetDevice(&gpu));
    LUID luid{};
    UINT mask;
    CU(cuDeviceGetLuid((char *)&luid, &mask, gpu));
    ComPtr<IDXGIFactory6> factory;
    DX(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)));
    ComPtr<IDXGIAdapter1> adapter;
    DX(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter)));
    DX(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)));
    D3D12_COMMAND_QUEUE_DESC q{};
    DX(dev->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)));
    DX(queue->GetTimestampFrequency(&hz));
    DX(dev->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence)));
    HANDLE h;
    DX(dev->CreateSharedHandle(fence.Get(), nullptr, GENERIC_ALL, nullptr, &h));
    CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC sd{};
    sd.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE;
    sd.handle.win32.handle = h;
    auto er = cuImportExternalSemaphore(&sem, &sd);
    CloseHandle(h);
    CU(er);
    geo.init(56 * P, true);
    display.init(16ull * P, false);
    addresses[0] = geo.ptr;
    addresses[1] = display.ptr;
    D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 18, 0};
    DX(dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&stamps)));
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = 144;
    bd.Height = bd.DepthOrArraySize = bd.MipLevels = bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    DX(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                    nullptr, IID_PPV_ARGS(&clockbuf)));
    initDraw(v, count, indices, n, light);
    inputFrame.init(16ull * 1280 * 720, true);
    addresses[2] = inputFrame.ptr;
    if (!window)
        return 0;
    auto inst = GetModuleHandleW(nullptr);
    WNDCLASSW wc{};
    wc.hInstance = inst;
    wc.lpfnWndProc = DefWindowProcW;
    wc.lpszClassName = L"HighRateComparison";
    RegisterClassW(&wc);
    wnd = CreateWindowExW(0, wc.lpszClassName, L"C4S + H6 timing",
                          WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE, CW_USEDEFAULT,
                          CW_USEDEFAULT, 800, 480, 0, 0, inst, nullptr);
    if (!wnd)
        return 3;
    DXGI_SWAP_CHAIN_DESC1 s{};
    s.Width = W;
    s.Height = H;
    s.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    s.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    s.SampleDesc.Count = 1;
    s.BufferCount = 3;
    s.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    ComPtr<IDXGISwapChain1> sw;
    DX(factory->CreateSwapChainForHwnd(queue.Get(), wnd, &s, nullptr, nullptr, &sw));
    DX(sw.As(&swap));
    return 0;
} catch (int i) {
    return i;
}
// modes 11/12/14 are full4, low4 and half4. 2x uses the same second phase.
API render(int mode, int slot, int multiple, const float *camera, const float *previous,
           const float *jitter) try {
    auto l = draw.start();
    const float *key = camera + 36;
    base.submit(l, key, jitter);
    barrier(l, inputFrame.res.Get(), D3D12_RESOURCE_STATE_COMMON, UAV);
    base.bind(l);
    l->SetComputeRootUnorderedAccessView(1, inputFrame.res->GetGPUVirtualAddress());
    l->SetComputeRoot32BitConstants(0, 12, key, 0);
    l->SetComputeRoot32BitConstants(0, 12, previous, 12);
    l->SetComputeRoot32BitConstants(0, 2, jitter, 24);
    l->SetComputeRoot32BitConstants(0, 12, sun, 28);
    l->SetPipelineState(shade.Get());
    l->Dispatch(160, 90, 1);
    barrier(l, inputFrame.res.Get(), UAV, D3D12_RESOURCE_STATE_COMMON);
    ts(l, 0);
    barrier(l, geo.res.Get(), D3D12_RESOURCE_STATE_COMMON, UAV);
    high.bind(l);
    l->SetComputeRootUnorderedAccessView(1, geo.res->GetGPUVirtualAddress());
    for (int t = 0; t < 4; t++) {
        int i = (mode == 14 && t < 2) ? 1 - t : t;
        if (multiple == 2 && !(i & 1)) {
            ts(l, 1 + 2 * t);
            ts(l, 2 + 2 * t);
            continue;
        }
        struct Info {
            float x, y;
            UINT z, id;
        } info{0, 0, UINT((i == 3 ? slot : 2 + i) * P * 8), UINT((40 + 4 * i) * P)};
        if (mode == 14 && (i == 0 || i == 2)) {
            if (t == 1) {
                D3D12_RESOURCE_BARRIER b{};
                b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
                b.UAV.pResource = geo.res.Get();
                l->ResourceBarrier(1, &b);
            }
            ts(l, 1 + 2 * t);
            l->SetPipelineState(pipeline[2].Get());
            l->SetComputeRoot32BitConstants(0, 4, &info, 0);
            l->SetComputeRoot32BitConstants(0, 12, camera + 12 * i, 4);
            l->SetComputeRoot32BitConstants(0, 12, camera + 12, 16);
            l->Dispatch(W / 16, H / 8, 1);
            ts(l, 2 + 2 * t);
            continue;
        }
        if (i == 3 && (mode == 12 || mode == 14)) {
            ts(l, 1 + 2 * t);
            info.x = jitter[0];
            info.y = jitter[1];
            base.bind(l);
            l->SetPipelineState(pipeline[1].Get());
            l->SetComputeRoot32BitConstants(0, 4, &info, 0);
            l->Dispatch(W / 16, H / 8, 1);
            ts(l, 2 + 2 * t);
            continue;
        }
        high.submit(l, camera + 12 * i, nullptr);
        ts(l, 1 + 2 * t);
        high.bind(l);
        l->SetPipelineState(pipeline[0].Get());
        l->SetComputeRoot32BitConstants(0, 4, &info, 0);
        l->Dispatch(W / 16, H / 8, 1);
        ts(l, 2 + 2 * t);
    }
    barrier(l, geo.res.Get(), UAV, D3D12_RESOURCE_STATE_COMMON);
    ts(l, 9);
    l->ResolveQueryData(stamps.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 10, clockbuf.Get(), 0);
    draw.run();
    DX(queue->Signal(fence.Get(), ++seq));
    return 0;
} catch (int i) {
    return i;
}
API acquire(CUstream stream) try {
    CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS a{};
    a.params.fence.value = seq;
    CU(cuWaitExternalSemaphoresAsync(&sem, &a, 1, stream));
    return 0;
} catch (int i) {
    return i;
}
API drain() try {
    sync();
    return 0;
} catch (int i) {
    return i;
}
API geometryTime(double *ms) try {
    UINT64 *a;
    DX(clockbuf->Map(0, nullptr, (void **)&a));
    *ms = (a[9] - a[0]) * 1000. / hz;
    clockbuf->Unmap(0, nullptr);
    return 0;
} catch (int i) {
    return i;
}
API show(int multiple) try {
    MSG msg;
    while (PeekMessage(&msg, nullptr, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessage(&msg);
    }
    if (!IsWindow(wnd))
        return 4;
    for (int k = 4 / multiple - 1; k < 4; k += 4 / multiple) {
        auto l = present[k].start();
        R back;
        DX(swap->GetBuffer(swap->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&back)));
        ts(l, 10 + k * 2);
        barrier(l, back.Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_TEXTURE_COPY_LOCATION a{}, b{};
        a.pResource = back.Get();
        b.pResource = display.res.Get();
        b.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        b.PlacedFootprint.Offset = k * 4ull * P;
        b.PlacedFootprint.Footprint = {DXGI_FORMAT_R8G8B8A8_UNORM, W, H, 1, W * 4};
        l->CopyTextureRegion(&a, 0, 0, 0, &b, nullptr);
        barrier(l, back.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
        ts(l, 11 + k * 2);
        present[k].run();
        back.Reset();
        auto hr = swap->Present(0, 0);
        if (hr != S_OK) {
            fprintf(stderr, "present %08x\n", unsigned(hr));
            return 6;
        }
    }
    sync();
    return 0;
} catch (int i) {
    return i;
}
API finish() try {
    sync();
    inputFrame.close();
    swap.Reset();
    if (wnd)
        DestroyWindow(wnd);
    geo.close();
    display.close();
    CU(cuDestroyExternalSemaphore(sem));
    return 0;
} catch (int i) {
    return i;
}

#include "textures.hpp"
