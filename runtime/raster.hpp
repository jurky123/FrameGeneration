#include <vector>
// One static indexed scene. The shadow pass runs once, the key once per
// interval and the light-weight 4x coverage pass once per requested phase.
struct Vertex {
    float xyz[3];
    unsigned paint;
};
R vertices, elements;
UINT indexCount;
struct Batch {
    UINT first, count;
    INT base;
};
std::vector<Batch> batches;
// Preserve draw order across the split. A triangle never crosses an index batch.
R upload(const void *, UINT);
void uploadIndices(const unsigned *indices, int n) {
    std::vector<unsigned short> local;
    local.reserve(n);
    batches.clear();
    for (int start = 0; start < n;) {
        unsigned lo = indices[start], hi = lo;
        int end = start;
        while (end < n) {
            unsigned a = indices[end], b = indices[end + 1], c = indices[end + 2];
            unsigned nextLo = std::min({lo, a, b, c}), nextHi = std::max({hi, a, b, c});
            if (nextHi - nextLo >= 65536)
                break;
            lo = nextLo;
            hi = nextHi;
            end += 3;
        }
        if (start == end)
            throw 7; // caller must first compact a non-local mesh
        batches.push_back({UINT(start), UINT(end - start), INT(lo)});
        for (int k = start; k < end; ++k)
            local.push_back((unsigned short)(indices[k] - lo));
        start = end;
    }
    elements = upload(local.data(), UINT(local.size() * 2));
}
R upload(const void *src, UINT bytes) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = bytes;
    d.Height = d.DepthOrArraySize = d.MipLevels = d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    R cpu, gpu;
    DX(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ,
                                    nullptr, IID_PPV_ARGS(&cpu)));
    void *a;
    DX(cpu->Map(0, nullptr, &a));
    memcpy(a, src, bytes);
    cpu->Unmap(0, nullptr);
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    DX(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST,
                                    nullptr, IID_PPV_ARGS(&gpu)));
    auto l = draw.start();
    l->CopyBufferRegion(gpu.Get(), 0, cpu.Get(), 0, bytes);
    barrier(l, gpu.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ);
    draw.run();
    sync();
    return gpu;
}
ComPtr<ID3DBlob> compile(const wchar_t *path, const char *name, const char *stage) {
    ComPtr<ID3DBlob> code, err;
    auto hr = D3DCompileFromFile(path, nullptr, nullptr, name, stage, D3DCOMPILE_OPTIMIZATION_LEVEL3,
                                 0, &code, &err);
    if (err)
        fprintf(stderr, "%s\n", (char *)err->GetBufferPointer());
    DX(hr);
    return code;
}
float sun[12];
struct Pass {
    ComPtr<ID3D12DescriptorHeap> srv, rtv, dsv;
    ComPtr<ID3D12PipelineState> raster;
    R depth, ids;
    int w, h;
    bool low, light;
    void init(int width, int height, int samples, bool shadow, ID3D12Resource *shadowMap) {
        w = width;
        h = height;
        light = shadow;
        low = width == 1280;
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
        hd.NumDescriptors = 1;
        DX(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtv)));
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
        DX(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&dsv)));
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = 3;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        DX(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&srv)));
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width = w;
        d.Height = h;
        d.DepthOrArraySize = d.MipLevels = 1;
        d.SampleDesc = {UINT(samples), 0};
        d.Format = DXGI_FORMAT_R32_TYPELESS;
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        D3D12_CLEAR_VALUE clear{};
        clear.Format = DXGI_FORMAT_D32_FLOAT;
        DX(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, READ, &clear,
                                        IID_PPV_ARGS(&depth)));
        D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
        dv.Format = DXGI_FORMAT_D32_FLOAT;
        dv.ViewDimension =
            samples > 1 ? D3D12_DSV_DIMENSION_TEXTURE2DMS : D3D12_DSV_DIMENSION_TEXTURE2D;
        dev->CreateDepthStencilView(depth.Get(), &dv, dsv->GetCPUDescriptorHandleForHeapStart());
        d.Format = low ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R8_UINT;
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        clear = {};
        clear.Format = d.Format;
        DX(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, READ, &clear,
                                        IID_PPV_ARGS(&ids)));
        dev->CreateRenderTargetView(ids.Get(), nullptr, rtv->GetCPUDescriptorHandleForHeapStart());
        auto ptr = srv->GetCPUDescriptorHandleForHeapStart();
        auto step = dev->GetDescriptorHandleIncrementSize(hd.Type);
        D3D12_SHADER_RESOURCE_VIEW_DESC view{};
        view.Format = DXGI_FORMAT_R32_FLOAT;
        view.ViewDimension =
            samples > 1 ? D3D12_SRV_DIMENSION_TEXTURE2DMS : D3D12_SRV_DIMENSION_TEXTURE2D;
        view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        if (samples == 1)
            view.Texture2D.MipLevels = 1;
        dev->CreateShaderResourceView(depth.Get(), &view, ptr);
        ptr.ptr += step;
        view.Format = d.Format;
        dev->CreateShaderResourceView(ids.Get(), &view, ptr);
        if (shadowMap) {
            ptr.ptr += step;
            view.Format = DXGI_FORMAT_R32_FLOAT;
            dev->CreateShaderResourceView(shadowMap, &view, ptr);
        }
        auto v = compile(L"runtime/raster.hlsl", "vs", "vs_5_1"),
             p = compile(L"runtime/raster.hlsl", "ps", "ps_5_1");
        D3D12_GRAPHICS_PIPELINE_STATE_DESC g{};
        g.pRootSignature = root.Get();
        g.VS = {v->GetBufferPointer(), v->GetBufferSize()};
        g.PS = {p->GetBufferPointer(), p->GetBufferSize()};
        g.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        g.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        g.RasterizerState.DepthClipEnable = TRUE;
        g.RasterizerState.MultisampleEnable = samples > 1;
        g.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        g.DepthStencilState.DepthEnable = TRUE;
        g.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        g.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_GREATER;
        g.SampleMask = ~0u;
        g.SampleDesc = d.SampleDesc;
        g.NumRenderTargets = 1;
        g.RTVFormats[0] = d.Format;
        g.DSVFormat = dv.Format;
        g.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        DX(dev->CreateGraphicsPipelineState(&g, IID_PPV_ARGS(&raster)));
    }
    void bind(CL *l) {
        ID3D12DescriptorHeap *heaps[] = {srv.Get()};
        l->SetDescriptorHeaps(1, heaps);
        l->SetComputeRootSignature(root.Get());
        l->SetComputeRootDescriptorTable(2, srv->GetGPUDescriptorHandleForHeapStart());
    }
    void submit(CL *l, const float *cam, const float *jitter) {
        barrier(l, depth.Get(), READ, DS);
        barrier(l, ids.Get(), READ, RT);
        auto d = dsv->GetCPUDescriptorHandleForHeapStart(),
             r = rtv->GetCPUDescriptorHandleForHeapStart();
        l->ClearDepthStencilView(d, D3D12_CLEAR_FLAG_DEPTH, 0, 0, 0, nullptr);
        float zero[4] = {};
        l->ClearRenderTargetView(r, zero, 0, nullptr);
        l->OMSetRenderTargets(1, &r, FALSE, &d);
        l->SetGraphicsRootSignature(root.Get());
        l->SetPipelineState(raster.Get());
        D3D12_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
        D3D12_RECT sc{0, 0, w, h};
        l->RSSetViewports(1, &vp);
        l->RSSetScissorRects(1, &sc);
        l->SetGraphicsRoot32BitConstants(0, 12, cam, 0);
        l->SetGraphicsRoot32BitConstants(0, 2, jitter ? jitter : zero, 12);
        l->SetGraphicsRoot32BitConstant(0, low, 14);
        l->SetGraphicsRoot32BitConstant(0, light, 15);
        D3D12_INDEX_BUFFER_VIEW ib{elements->GetGPUVirtualAddress(), indexCount * 2,
                                   DXGI_FORMAT_R16_UINT};
        l->IASetIndexBuffer(&ib);
        l->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        // SV_VertexID addresses the local SRV. Offset the view explicitly
        // because this vertex shader fetches a StructuredBuffer instead of an IA stream.
        for (const auto &batch : batches) {
            l->SetGraphicsRootShaderResourceView(3, vertices->GetGPUVirtualAddress() +
                                                    size_t(batch.base) * sizeof(Vertex));
            l->DrawIndexedInstanced(batch.count, 1, batch.first, 0, 0);
        }
        barrier(l, depth.Get(), DS, READ);
        barrier(l, ids.Get(), RT, READ);
    }
} base, high, shadow;
void initDraw(const Vertex *v, int count, const unsigned *indices, int n, const float *light) {
    vertices = upload(v, count * sizeof(Vertex));
    uploadIndices(indices, n);
    indexCount = n;
    D3D12_DESCRIPTOR_RANGE range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0, 0, 0};
    D3D12_ROOT_PARAMETER p[4]{};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    p[0].Constants = {0, 0, 40};
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    p[1].Descriptor = {0, 0};
    p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    p[2].DescriptorTable = {1, &range};
    p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    p[3].Descriptor = {3, 0};
    D3D12_ROOT_SIGNATURE_DESC desc{4, p, 0, nullptr,
                                   D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
    ComPtr<ID3DBlob> b;
    DX(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &b, nullptr));
    DX(dev->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(), IID_PPV_ARGS(&root)));
    shadow.init(4096, 4096, 1, true, nullptr);
    base.init(1280, 720, 1, false, shadow.depth.Get());
    high.init(W, H, 4, false, nullptr);
    memcpy(sun, light, sizeof(sun));
    shadow.submit(draw.start(), sun, nullptr);
    draw.run();
    sync();
    auto compute = [](const wchar_t *file, const char *name, ComPtr<ID3D12PipelineState> &state) {
        auto c = compile(file, name, "cs_5_0");
        D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
        d.pRootSignature = root.Get();
        d.CS = {c->GetBufferPointer(), c->GetBufferSize()};
        DX(dev->CreateComputePipelineState(&d, IID_PPV_ARGS(&state)));
    };
    compute(L"gpu/pack.hlsl", "pack", pipeline[0]);
    compute(L"gpu/reuse.hlsl", "lift", pipeline[1]);
    compute(L"gpu/warp.hlsl", "shift", pipeline[2]);
    compute(L"runtime/shade.hlsl", "shade", shade);
}
