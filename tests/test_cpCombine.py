#
# LSST Data Management System
#
# Copyright 2026 AURA/LSST.
#
# This product includes software developed by the
# LSST Project (http://www.lsst.org/).
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the LSST License Statement and
# the GNU General Public License along with this program.  If not,
# see <http://www.lsstcorp.org/LegalNotices/>.
#
"""Test cases for the combination of calibration exposures."""

import unittest

import numpy as np

import lsst.afw.image as afwImage
import lsst.utils.tests
from lsst.cp.pipe import CalibCombineTask
from lsst.daf.base import DateTime
from lsst.geom import Box2I, Extent2I, Point2I
from lsst.ip.isr import isrMock
from lsst.pipe.base import InMemoryDatasetHandle


class RecordingHandle(InMemoryDatasetHandle):
    """A dataset handle that records the components that are read."""

    def get(self, *, component=None, **kwargs):
        self.__dict__.setdefault("components", []).append(component)
        return super().get(component=component, **kwargs)


class CalibCombineTestCase(lsst.utils.tests.TestCase):
    """Test the combination of calibration exposures."""

    def setUp(self):
        mock = isrMock.IsrMock()
        self.detector = mock.getExposure().getDetector()
        self.bbox = self.detector.getBBox()
        self.assertGreater(len(self.detector), 1)
        self.rng = np.random.default_rng(12345)
        # A different scale for each amplifier.
        self.ampScales = [2.0 + 0.3*i for i in range(len(self.detector))]
        self.scaleArray = np.zeros((self.bbox.getHeight(), self.bbox.getWidth()), dtype=np.float32)
        for amp, scale in zip(self.detector, self.ampScales):
            self.scaleArray[amp.getBBox().slices] = scale
        self.assertTrue(np.all(self.scaleArray > 0))

    def makeExposure(self, level, expTime=1.0):
        """Make an exposure with noise around a level.

        Parameters
        ----------
        level : `float`
            Mean of the image.
        expTime : `float`, optional
            Exposure time.

        Returns
        -------
        exposure : `lsst.afw.image.ExposureF`
            The exposure, with the detector and a `VisitInfo`.
        """
        exposure = afwImage.ExposureF(self.bbox)
        shape = exposure.image.array.shape
        exposure.image.array[:] = self.rng.normal(level, 5.0, shape)
        exposure.variance.array[:] = self.rng.uniform(20.0, 30.0, shape)
        exposure.setDetector(self.detector)
        exposure.setFilter(afwImage.FilterLabel(band="r", physical="r_03"))
        exposure.info.setVisitInfo(
            afwImage.VisitInfo(exposureTime=expTime, darkTime=expTime,
                               date=DateTime(60000.0, DateTime.MJD, DateTime.TAI))
        )
        return exposure

    def test_applyScaleAmplifiers(self):
        """Test that each pixel is divided by the scale of its amplifier."""
        task = CalibCombineTask()
        exposure = self.makeExposure(1000.0)
        width, height = self.bbox.getDimensions()
        for bbox in (
            self.bbox,
            # A strip that crosses the boundary between rows of amplifiers.
            Box2I(Point2I(0, height//2 - 7), Extent2I(width, 20)),
            # A part of one amplifier.
            Box2I(Point2I(3, 5), Extent2I(11, 9)),
        ):
            with self.subTest(bbox=str(bbox)):
                region = exposure.Factory(exposure, bbox, deep=True)
                task.applyScale(region, bbox, self.ampScales)
                scale = self.scaleArray[bbox.slices]
                np.testing.assert_array_equal(region.image.array, exposure[bbox].image.array/scale)
                np.testing.assert_allclose(region.variance.array, exposure[bbox].variance.array/scale**2,
                                           rtol=1e-6)
                np.testing.assert_array_equal(region.mask.array, exposure[bbox].mask.array)

    def test_combineAmplifierScales(self):
        """Test the mean of exposures with a scale for each amplifier."""
        config = CalibCombineTask.ConfigClass()
        config.calibrationType = "flat"
        config.exposureScaling = "InputList"
        config.scalingLevel = "AMP"
        config.combine = "MEAN"
        # Regions with a height that does not divide that of the detector.
        config.subregionSize = [self.bbox.getWidth(), 30]
        self.assertNotEqual(self.bbox.getHeight() % 30, 0)
        task = CalibCombineTask(config=config)

        factors = {1: 1.0, 2: 1.5, 3: 0.7}
        exposures = {visit: self.makeExposure(1000.0*factor) for visit, factor in factors.items()}
        detectorId = self.detector.getId()
        scales = {
            "expScale": {
                detectorId: {
                    amp.getName(): {visit: scale*factor for visit, factor in factors.items()}
                    for amp, scale in zip(self.detector, self.ampScales)
                }
            }
        }
        dims = [{"exposure": visit, "detector": detectorId} for visit in exposures]
        # The handles share the pixels of the exposures, and these are scaled
        # in place.
        expected = np.mean([exposures[visit].image.array/(self.scaleArray*factor)
                            for visit, factor in factors.items()], axis=0)
        handles = [InMemoryDatasetHandle(exposure, **dim) for exposure, dim in zip(exposures.values(), dims)]
        combined = task.run(handles, inputScales=scales, inputDims=dims).outputData

        np.testing.assert_allclose(combined.image.array, expected, rtol=1e-5)
        self.assertEqual(combined.getDetector().getId(), detectorId)

    def test_combineReadsOnlyPixels(self):
        """Test that regions are read without the other components of the
        exposures, which can take longer to read than the pixels.
        """
        config = CalibCombineTask.ConfigClass()
        config.calibrationType = "bias"
        config.exposureScaling = "Unity"
        config.subregionSize = [self.bbox.getWidth(), 30]
        task = CalibCombineTask(config=config)
        handles = [RecordingHandle(self.makeExposure(10.0)) for _ in range(3)]
        task.run(handles)
        for handle in handles:
            # None stands for the complete exposure.
            self.assertNotIn(None, handle.components)
            self.assertLessEqual(handle.components.count("detector"), 1)


class MemoryTester(lsst.utils.tests.MemoryTestCase):
    """Test for file leaks."""


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
