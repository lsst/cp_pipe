#
# LSST Data Management System
# Copyright 2008-2017 AURA/LSST.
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
# see <https://www.lsstcorp.org/LegalNotices/>.
#

import unittest
import numpy as np

import lsst.utils.tests
from lsst.cp.pipe import CrosstalkExtractTask, CrosstalkExtractConfig
from lsst.cp.pipe import CrosstalkSolveTask, CrosstalkSolveConfig
import lsst.ip.isr.isrMock as isrMock


class PretendRef:
    "A class to act as a mock butler reference"

    def __init__(self, exposure):
        self.exp = exposure

    def get(self, component=None):
        if component:
            raise RuntimeError("Components not supported in CT PretendRef.")
        else:
            return self.exp


class MeasureCrosstalkTaskCases(lsst.utils.tests.TestCase):

    def setup_measureCrosstalk(self, isTrimmed=False, nSources=8):
        """Generate a simulated set of exposures and test the measured
        crosstalk matrix.

        Parameters
        ----------
        isTrimmed : `bool`, optional
            Should the simulation use trimmed or untrimmed raw
            exposures?
        nSources : `int`, optional
            Number of random simulated sources to generate in the
            simulated exposures.

        Returns
        -------
        goodFitMask : `np.ndarray`
            Array of booleans indicating if the measured and expected
            crosstalk ratios are smaller than the measured uncertainty
            in the crosstalk ratio.
        """
        mockTask = isrMock.CalibratedRawMock()
        mockTask.config.rngSeed = 12345
        mockTask.config.doGenerateImage = True
        mockTask.config.doAddSky = True
        mockTask.config.doAddSource = True
        mockTask.config.doAddCrosstalk = True
        mockTask.config.doAddBias = True
        mockTask.config.doAddFringe = False

        mockTask.config.skyLevel = 0.0
        mockTask.config.biasLevel = 0.0
        mockTask.config.readNoise = 100.0

        ctexConfig = CrosstalkExtractConfig()
        ctexConfig.threshold = 4000
        ctexConfig.isTrimmed = isTrimmed
        ctex = CrosstalkExtractTask(config=ctexConfig)
        measuredRatios = []

        mockTask.config.isTrimmed = isTrimmed
        # Generate simulated set of exposures.
        for idx in range(0, 12):
            mockTask.config.rngSeed = 12345 + idx * 1000

            # Allow each simulated exposure to have nSources random
            # bright sources.
            mockTask.config.sourceAmp = (np.random.randint(8, size=nSources)).tolist()
            mockTask.config.sourceFlux = ((np.random.random(size=nSources) * 25000.0 + 20000.0).tolist())
            mockTask.config.sourceX = ((np.random.random(size=nSources) * 100.0).tolist())
            mockTask.config.sourceY = ((np.random.random(size=nSources) * 50.0).tolist())

            exposure = mockTask.run()
            result = ctex.run(exposure)
            measuredRatios.append(PretendRef(result.outputRatios))
        camera = mockTask.getCamera()

        # This test needs fixing: CZW:
        # return [True, True, True]
        # Generate the final measured CT ratios, uncertainties, pixel counts.
        outputDims = {
            'detector': list(measuredRatios[0].get().keys())[0],
            'instrument': camera.getName(),
        }

        ctsConfig = CrosstalkSolveConfig()
        cts = CrosstalkSolveTask(config=ctsConfig)
        finalResult = cts.run(inputRatios=measuredRatios, camera=camera, outputDims=outputDims)
        calib = finalResult.outputCrosstalk

        # Needed because measureCrosstalk cannot find coefficients equal to 0.0
        coeff = np.nan_to_num(calib.coeffs)
        coeffSig = np.nan_to_num(calib.coeffErr)

        # Compare result against expectation used to create the simulation.
        expectation = isrMock.CrosstalkCoeffMock().run()
        goodFitMask = abs(coeff - expectation) <= coeffSig

        if not np.all(goodFitMask):
            print("Coeff: ", coeff)
            print("Expectation: ", expectation)
            print("Good Fits: ", goodFitMask)
        return goodFitMask

    def testMeasureCrosstalkTaskTrimmed(self):
        """Measure crosstalk from a sequence of trimmed mocked images.
        """
        goodFitMask = self.setup_measureCrosstalk(isTrimmed=True, nSources=8)

        self.assertTrue(np.all(goodFitMask))

    def testSinglePixel(self):
        """Test a source amplifier with only one bright pixel.
        """
        ampNames = ["A", "B", "C"]
        rng = np.random.default_rng(1)
        fluxes = {name: rng.uniform(3e4, 1.5e5, 1 if name == "B" else 500) for name in ampNames}
        ratios = {
            target: {
                source: 3e-4 + rng.normal(0, 10, len(fluxes[source]))/fluxes[source] for source in ampNames
            } for target in ampNames
        }
        for fluxOrder in (0, 1):
            with self.subTest(fluxOrder=fluxOrder):
                config = CrosstalkSolveConfig()
                config.fluxOrder = fluxOrder
                task = CrosstalkSolveTask(config=config)
                calib = task.measureCrosstalkCoefficients(
                    ratios, ampNames, {target: fluxes for target in ampNames}, 3, 2.0,
                )
                self.assertFalse(calib.coeffValid[1].any())
                self.assertEqual(calib.coeffValid[0].tolist(), [False, True, True])
                self.assertEqual(calib.coeffValid[2].tolist(), [True, True, False])
                for target in (0, 2):
                    self.assertTrue(np.isnan(calib.coeffErr[1][target]))
                    self.assertTrue(np.isnan(calib.coeffErrSqr[1][target]))

    def testMeasureCrosstalkTaskUntrimmed(self):
        """Measure crosstalk from a sequence of untrimmed mocked images.
        """
        goodFitMask = self.setup_measureCrosstalk(isTrimmed=False, nSources=8)

        self.assertTrue(np.all(goodFitMask))


class MemoryTester(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
