import unittest

import numpy as np

from framegen.demo import key, project, visibility
from framegen.reconstruct import interval


class SequenceTest(unittest.TestCase):
    def test_real_key_history(self):
        # Choose an interval where the foreground support crosses the cabin.
        keys = [key(t) for t in range(-3, 5)]
        before = [item.rgb.copy() for item in keys]
        times = []

        def observed(x, y, time):
            times.append(time)
            return visibility(x, y, time)

        four = dict(interval(keys, observed, project, 4))
        two = dict(interval(keys, visibility, project, 2))
        self.assertEqual(list(four), [3.25, 3.5, 3.75, 4.0])
        self.assertEqual(set(times), {3.25, 3.5, 3.75})
        self.assertEqual(len({v.tobytes() for v in four.values()}), 4)
        for time, image in two.items():
            np.testing.assert_array_equal(image, four[time])
        for item, saved in zip(keys, before):
            np.testing.assert_array_equal(item.rgb, saved)
        for frame in four.values():
            self.assertEqual(frame.shape, (270, 480, 3))
            self.assertTrue(np.isfinite(frame).all())
