#
# LSST Data Management System
#
# Copyright 2008-2017  AURA/LSST.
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
"""Test cases for lsst.cp.pipe.MeasureDefectsTask."""

import os
import tempfile
import unittest
import numpy as np
import copy
from scipy.interpolate import Akima1DInterpolator

import lsst.utils
import lsst.utils.tests

import lsst.afw.image as afwImage
import lsst.ip.isr as ipIsr
import lsst.cp.pipe as cpPipe
from lsst.ip.isr import isrMock, countMaskedPixels
from lsst.geom import Box2I, Point2I, Extent2I
from lsst.daf.base import PropertyList


class MeasureDefectsTaskTestCase(lsst.utils.tests.TestCase):
    """A test case for the defect finding task."""

    def setUp(self):
        self.defaultConfig = cpPipe.MeasureDefectsTask.ConfigClass()

        self.flatMean = 2000
        self.darkMean = 1
        self.readNoiseAdu = 10
        self.nSigmaBright = 8
        self.nSigmaDark = 8

        mockImageConfig = isrMock.IsrMock.ConfigClass()

        # flatDrop is not really relevant as we replace the data
        # but good to note it in case we change how this image is made
        mockImageConfig.flatDrop = 0.99999
        mockImageConfig.isTrimmed = True

        self.flatExp = isrMock.FlatMock(config=mockImageConfig).run()
        (shapeY, shapeX) = self.flatExp.getDimensions()
        # x, y, size tuples
        # always put edge defects at the start and change the value of nEdge

        self.brightDefects = [(0, 15, 3, 3), (100, 123, 1, 1)]

        self.darkDefects = [(5, 0, 1, 1), (7, 62, 2, 2)]

        nEdge = 1  # NOTE: update if more edge defects are included
        self.noEdges = slice(nEdge, None)
        self.onlyEdges = slice(0, nEdge)

        self.darkBBoxes = [Box2I(Point2I(x, y), Extent2I(sx, sy)) for (x, y, sx, sy) in self.darkDefects]
        self.brightBBoxes = [Box2I(Point2I(x, y), Extent2I(sx, sy)) for (x, y, sx, sy) in self.brightDefects]

        flatWidth = np.sqrt(self.flatMean) + self.readNoiseAdu
        darkWidth = self.readNoiseAdu
        self.rng = np.random.RandomState(0)
        flatData = self.rng.normal(self.flatMean, flatWidth, (shapeX, shapeY))
        darkData = self.rng.normal(self.darkMean, darkWidth, (shapeX, shapeY))

        # NOTE: darks and flats have same defects applied deliberately to both
        for defect in self.brightDefects:
            y, x, sy, sx = defect
            # are these actually the numbers we want?
            flatData[x:x+sx, y:y+sy] += self.nSigmaBright * flatWidth
            darkData[x:x+sx, y:y+sy] += self.nSigmaBright * darkWidth

        for defect in self.darkDefects:
            y, x, sy, sx = defect
            # are these actually the numbers we want?
            flatData[x:x+sx, y:y+sy] -= self.nSigmaDark * flatWidth
            darkData[x:x+sx, y:y+sy] -= self.nSigmaDark * darkWidth

        self.darkExp = self.flatExp.clone()
        self.spareImage = self.flatExp.clone()  # for testing edge bits and misc

        self.flatExp.image.array[:] = flatData
        self.darkExp.image.array[:] = darkData

        self.defaultTask = cpPipe.MeasureDefectsTask()

        self.allDefectsList = ipIsr.Defects()
        self.brightDefectsList = ipIsr.Defects()
        self.darkDefectsList = ipIsr.Defects()

        # Set image types, the defects code will use them.
        metaDataFlat = PropertyList()
        metaDataFlat["IMGTYPE"] = "FLAT"
        self.flatExp.setMetadata(metaDataFlat)

        metaDataDark = PropertyList()
        metaDataDark["IMGTYPE"] = "DARK"
        self.darkExp.setMetadata(metaDataDark)

        with self.allDefectsList.bulk_update():
            with self.brightDefectsList.bulk_update():
                for d in self.brightBBoxes:
                    self.brightDefectsList.append(d)
                    self.allDefectsList.append(d)

            with self.darkDefectsList.bulk_update():
                for d in self.darkBBoxes:
                    self.darkDefectsList.append(d)
                    self.allDefectsList.append(d)

    def check_maskBlocks(self, inputDefects, expectedDefects):
        """A helper function for the tests of
        maskBlocksIfIntermitentBadPixelsInColumn.

        """
        config = copy.copy(self.defaultConfig)
        config.badOnAndOffPixelColumnThreshold = 10
        config.goodPixelColumnGapThreshold = 5
        config.nPixBorderUpDown = 0
        config.nPixBorderLeftRight = 0

        task = self.defaultTask
        task.config = config

        defectsWithColumns, count = task.maskBlocksIfIntermitentBadPixelsInColumn(inputDefects)
        boxesMeasured = []
        for defect in defectsWithColumns:
            boxesMeasured.append(defect.getBBox())

        for boxInput in expectedDefects:
            self.assertIn(boxInput, boxesMeasured)

        # Check that the code did not mask anything extra by
        # looking in both the input list and "expanded-column" list.
        unionInputExpectedBoxes = []
        for defect in inputDefects:
            unionInputExpectedBoxes.append(defect.getBBox())
        for defect in expectedDefects:
            unionInputExpectedBoxes.append(defect)

        # Check that code doesn't mask more than it is supposed to.
        for boxMeas in boxesMeasured:
            self.assertIn(boxMeas, unionInputExpectedBoxes)

    def test_maskBlocks_full_column(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn.

        Tests that a contigous bad column does not get split by the
        code.

        The mock flat has a size of 200X204 pixels. This column has a
        maximum length of 50 pixels, otherwise there would be a split
        along the mock amp boundary.

        Plots can be found in DM-19903 on Jira.

        """

        defects = self.allDefectsList
        defects.append(Box2I(corner=Point2I(15, 1), dimensions=Extent2I(1, 50)))
        expectedDefects = [Box2I(corner=Point2I(15, 1), dimensions=Extent2I(1, 50))]

        self.check_maskBlocks(defects, expectedDefects)

    def test_maskBlocks_long_column(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn.

        Tests that a contigous bad column with Npix >=
        badOnAndOffPixelColumnThreshold (10) does not get split by the
        code.

        Plots can be found in DM-19903 on Jira.

        """

        expectedDefects = [Box2I(corner=Point2I(20, 1), dimensions=Extent2I(1, 25))]
        defects = self.allDefectsList
        defects.append(Box2I(corner=Point2I(20, 1), dimensions=Extent2I(1, 25)))

        self.check_maskBlocks(defects, expectedDefects)

    def test_maskBlocks_short_column(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn.

        Tests that a contigous bad column Npix <
        badOnAndOffPixelColumnThreshold (10) does not get split by the
        code.

        Plots can be found in DM-19903 on Jira.

        """

        expectedDefects = [Box2I(corner=Point2I(25, 1), dimensions=Extent2I(1, 8))]
        defects = self.allDefectsList
        defects.append(Box2I(corner=Point2I(25, 1), dimensions=Extent2I(1, 8)))

        self.check_maskBlocks(defects, expectedDefects)

    def test_maskBlocks_discontigous_to_single_block(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn.

        Npix discontiguous bad pixels in a column where Npix >=
        badOnAndOffPixelColumnThreshold (10) and gaps of good pixels <
        goodPixelColumnGapThreshold (5). Under these conditions, the
        whole block of bad pixels (including good gaps) should be
        masked.

        Plots can be found in DM-19903 on Jira.

        """

        expectedDefects = [Box2I(corner=Point2I(30, 1), dimensions=Extent2I(1, 48))]
        defects = self.allDefectsList
        badPixels = [Box2I(corner=Point2I(30, 1), dimensions=Extent2I(1, 2)),
                     Box2I(corner=Point2I(30, 5), dimensions=Extent2I(1, 3)),
                     Box2I(corner=Point2I(30, 11), dimensions=Extent2I(1, 5)),
                     Box2I(corner=Point2I(30, 19), dimensions=Extent2I(1, 5)),
                     Box2I(corner=Point2I(30, 27), dimensions=Extent2I(1, 4)),
                     Box2I(corner=Point2I(30, 34), dimensions=Extent2I(1, 15))]
        with defects.bulk_update():
            for badBox in badPixels:
                defects.append(badBox)

        self.check_maskBlocks(defects, expectedDefects)

    def test_maskBlocks_discontigous_less_than_thresholds(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn.

        Npix discontiguous bad pixels in a column where Npix <
        badOnAndOffPixelColumnThreshold (10) and gaps of good pixels <
        goodPixelColumnGapThreshold (5). Under these conditions, the
        expected defect boxes should be the same as the input boxes.

        Plots can be found in DM-19903 on Jira.

        """

        expectedDefects = [Box2I(corner=Point2I(35, 1), dimensions=Extent2I(1, 2)),
                           Box2I(corner=Point2I(35, 5), dimensions=Extent2I(1, 3)),
                           Box2I(corner=Point2I(35, 11), dimensions=Extent2I(1, 2))]
        defects = self.allDefectsList
        badPixels = [Box2I(corner=Point2I(35, 1), dimensions=Extent2I(1, 2)),
                     Box2I(corner=Point2I(35, 5), dimensions=Extent2I(1, 3)),
                     Box2I(corner=Point2I(35, 11), dimensions=Extent2I(1, 2))]
        with defects.bulk_update():
            for badBox in badPixels:
                defects.append(badBox)

        self.check_maskBlocks(defects, expectedDefects)

    def test_maskBlocks_more_than_thresholds(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn.

        Npix discontiguous bad pixels in a column where Npix <
        badOnAndOffPixelColumnThreshold (10) and gaps of good pixels <
        goodPixelColumnGapThreshold (5).  Npix=34 (> 10) bad pixels
        total, 1 "good" gap with 13 pixels big enough (13 >= 5 good
        pixels, from y=6 (1+5) to y=19).

        Plots can be found in DM-19903 on Jira.

        """

        expectedDefects = [Box2I(corner=Point2I(40, 1), dimensions=Extent2I(1, 7)),
                           Box2I(corner=Point2I(40, 19), dimensions=Extent2I(1, 30))]
        defects = self.allDefectsList
        badPixels = [Box2I(corner=Point2I(40, 1), dimensions=Extent2I(1, 2)),
                     Box2I(corner=Point2I(40, 5), dimensions=Extent2I(1, 3)),
                     Box2I(corner=Point2I(40, 19), dimensions=Extent2I(1, 5)),
                     Box2I(corner=Point2I(40, 27), dimensions=Extent2I(1, 4)),
                     Box2I(corner=Point2I(40, 34), dimensions=Extent2I(1, 15))]
        with defects.bulk_update():
            for badBox in badPixels:
                defects.append(badBox)

        self.check_maskBlocks(defects, expectedDefects)

    def test_maskBlocks_not_enough_bad_pixels_in_column(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn.

        Npix discontiguous bad pixels in a column where Npix <
        badOnAndOffPixelColumnThreshold (10) and and gaps of good
        pixels > goodPixelColumnGapThreshold (5). Since Npix <
        badOnAndOffPixelColumnThreshold, then it doesn't matter that
        the number of good pixels in gap >
        goodPixelColumnGapThreshold. 5<10 bad pixels total, 1 "good"
        gap big enough (29>=5 good pixels, from y =12 (10+2) to y=30)

        Plots can be found in DM-19903 on Jira.

        """

        expectedDefects = [Box2I(corner=Point2I(45, 10), dimensions=Extent2I(1, 2)),
                           Box2I(corner=Point2I(45, 30), dimensions=Extent2I(1, 3))]
        defects = self.allDefectsList
        badPixels = [Box2I(corner=Point2I(45, 10), dimensions=Extent2I(1, 2)),
                     Box2I(corner=Point2I(45, 30), dimensions=Extent2I(1, 3))]
        with defects.bulk_update():
            for badBox in badPixels:
                defects.append(badBox)

        self.check_maskBlocks(defects, expectedDefects)

    def test_maskBlocks_every_other_pixel_bad_greater_than_threshold(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn.

        Npix discontiguous bad pixels in a column where Npix >
        badOnAndOffPixelColumnThreshold (10) and every other pixel is
        bad.

        Plots can be found in DM-19903 on Jira.

        """

        expectedDefects = [Box2I(corner=Point2I(50, 10), dimensions=Extent2I(1, 31))]
        defects = self.allDefectsList
        badPixels = [Box2I(corner=Point2I(50, 10), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 12), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 14), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 16), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 18), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 20), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 22), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 24), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 26), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 28), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 30), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 32), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 34), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 36), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 38), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 40), dimensions=Extent2I(1, 1))]
        with defects.bulk_update():
            for badBox in badPixels:
                defects.append(badBox)

        self.check_maskBlocks(defects, expectedDefects)

    def test_maskBlocks_every_other_pixel_bad_less_than_threshold(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn.

        Npix discontiguous bad pixels in a column where Npix >
        badOnAndOffPixelColumnThreshold (10) and every other pixel is
        bad.

        Plots can be found in DM-19903 on Jira.

        """

        expectedDefects = [Box2I(corner=Point2I(55, 20), dimensions=Extent2I(1, 1)),
                           Box2I(corner=Point2I(55, 22), dimensions=Extent2I(1, 1)),
                           Box2I(corner=Point2I(55, 24), dimensions=Extent2I(1, 1)),
                           Box2I(corner=Point2I(55, 26), dimensions=Extent2I(1, 1)),
                           Box2I(corner=Point2I(55, 28), dimensions=Extent2I(1, 1)),
                           Box2I(corner=Point2I(55, 30), dimensions=Extent2I(1, 1))]
        defects = self.allDefectsList
        badPixels = [Box2I(corner=Point2I(55, 20), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(55, 22), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(55, 24), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(55, 26), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(55, 28), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(55, 30), dimensions=Extent2I(1, 1))]
        with defects.bulk_update():
            for badBox in badPixels:
                defects.append(badBox)

        self.check_maskBlocks(defects, expectedDefects)

    def test_maskBlocks_blobs_one_side_good_less_than_threshold(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn.

        Npix discontiguous bad pixels in column with "blobs" of "m"
        bad pixels to one side, m > badOnAndOffPixelColumnThreshold
        (10), number of good pixel in gaps between blobs <
        goodPixelColumnGapThreshold (5).

        Plots can be found in DM-19903 on Jira.

        """

        expectedDefects = [Box2I(corner=Point2I(60, 1), dimensions=Extent2I(1, 29)),
                           Box2I(corner=Point2I(61, 2), dimensions=Extent2I(2, 12))]
        defects = self.allDefectsList
        badPixels = [Box2I(corner=Point2I(60, 1), dimensions=Extent2I(1, 18)),
                     Box2I(corner=Point2I(60, 20), dimensions=Extent2I(1, 10)),
                     Box2I(corner=Point2I(61, 2), dimensions=Extent2I(2, 2)),
                     Box2I(corner=Point2I(61, 6), dimensions=Extent2I(2, 8))]
        with defects.bulk_update():
            for badBox in badPixels:
                defects.append(badBox)

        self.check_maskBlocks(defects, expectedDefects)

    def test_maskBlocks_blobs_other_side_good_less_than_threshold(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn.

        Npix discontiguous bad pixels in column with "blobs" of "m"
        bad pixels to the other side, m >
        badOnAndOffPixelColumnThreshold (10), number of good pixel in
        gaps between blobs < goodPixelColumnGapThreshold (5).

        Plots can be found in DM-19903 on Jira.

        """

        expectedDefects = [Box2I(corner=Point2I(70, 1), dimensions=Extent2I(1, 29)),
                           Box2I(corner=Point2I(68, 2), dimensions=Extent2I(2, 12))]
        defects = self.allDefectsList
        badPixels = [Box2I(corner=Point2I(70, 1), dimensions=Extent2I(1, 18)),
                     Box2I(corner=Point2I(70, 20), dimensions=Extent2I(1, 10)),
                     Box2I(corner=Point2I(68, 2), dimensions=Extent2I(2, 2)),
                     Box2I(corner=Point2I(68, 6), dimensions=Extent2I(2, 8))]
        with defects.bulk_update():
            for badBox in badPixels:
                defects.append(badBox)

        self.check_maskBlocks(defects, expectedDefects)

    def test_maskBlocks_blob_both_sides_good_less_than_threshold(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn.

        Npix discontiguous bad pixels in column with "blobs" of "m"
        bad pixels to both sides, m > badOnAndOffPixelColumnThreshold
        (10), number of good pixel in gaps between blobs <
        goodPixelColumnGapThreshold (5).

        Plots can be found in DM-19903 on Jira.

        """

        expectedDefects = [Box2I(corner=Point2I(75, 1), dimensions=Extent2I(1, 29)),
                           Box2I(corner=Point2I(73, 2), dimensions=Extent2I(2, 12)),
                           Box2I(corner=Point2I(76, 2), dimensions=Extent2I(2, 12))]
        defects = self.allDefectsList
        badPixels = [Box2I(corner=Point2I(75, 1), dimensions=Extent2I(1, 18)),
                     Box2I(corner=Point2I(75, 20), dimensions=Extent2I(1, 10)),
                     Box2I(corner=Point2I(73, 2), dimensions=Extent2I(2, 2)),
                     Box2I(corner=Point2I(73, 6), dimensions=Extent2I(2, 8)),
                     Box2I(corner=Point2I(76, 2), dimensions=Extent2I(2, 2)),
                     Box2I(corner=Point2I(76, 6), dimensions=Extent2I(2, 8))]
        with defects.bulk_update():
            for badBox in badPixels:
                defects.append(badBox)

        self.check_maskBlocks(defects, expectedDefects)

    def test_maskBlocks_blob_one_side_good_greater_than_threshold(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn.

        Npix discontiguous bad pixels in column with "blobs" of "m"
        bad pixels to one side, m > badOnAndOffPixelColumnThreshold
        (10), number of good pixel in gaps between blobs >
        goodPixelColumnGapThreshold (5).

        Plots can be found in DM-19903 on Jira.

        """

        expectedDefects = [Box2I(corner=Point2I(80, 1), dimensions=Extent2I(1, 29)),
                           Box2I(corner=Point2I(81, 2), dimensions=Extent2I(2, 2)),
                           Box2I(corner=Point2I(81, 8), dimensions=Extent2I(2, 8))]
        defects = self.allDefectsList
        badPixels = [Box2I(corner=Point2I(80, 1), dimensions=Extent2I(1, 18)),
                     Box2I(corner=Point2I(80, 20), dimensions=Extent2I(1, 10)),
                     Box2I(corner=Point2I(81, 2), dimensions=Extent2I(2, 2)),
                     Box2I(corner=Point2I(81, 8), dimensions=Extent2I(2, 8))]
        with defects.bulk_update():
            for badBox in badPixels:
                defects.append(badBox)

        self.check_maskBlocks(defects, expectedDefects)

    def test_maskBlocks_other_side_good_greater_than_threshold(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn.

        Npix discontiguous bad pixels in column with "blobs" of "m"
        bad pixels to the other side, m >
        badOnAndOffPixelColumnThreshold (10), number of good pixel in
        gaps between blobs > goodPixelColumnGapThreshold (5).

        Plots can be found in DM-19903 on Jira.

        """

        expectedDefects = [Box2I(corner=Point2I(87, 1), dimensions=Extent2I(1, 29)),
                           Box2I(corner=Point2I(85, 2), dimensions=Extent2I(2, 2)),
                           Box2I(corner=Point2I(85, 8), dimensions=Extent2I(2, 8))]
        defects = self.allDefectsList
        badPixels = [Box2I(corner=Point2I(87, 1), dimensions=Extent2I(1, 18)),
                     Box2I(corner=Point2I(87, 20), dimensions=Extent2I(1, 10)),
                     Box2I(corner=Point2I(85, 2), dimensions=Extent2I(2, 2)),
                     Box2I(corner=Point2I(85, 8), dimensions=Extent2I(2, 8))]
        with defects.bulk_update():
            for badBox in badPixels:
                defects.append(badBox)

        self.check_maskBlocks(defects, expectedDefects)

    def test_maskBlocks_both_sides_good_greater_than_threshold(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn.

        Npix discontiguous bad pixels in column with "blobs" of "m"
        bad pixels to both sides, m > badOnAndOffPixelColumnThreshold
        (10), number of good pixel in gaps between blobs >
        goodPixelColumnGapThreshold (5).

        Plots can be found in DM-19903 on Jira.

        """

        expectedDefects = [Box2I(corner=Point2I(93, 1), dimensions=Extent2I(1, 34)),
                           Box2I(corner=Point2I(91, 2), dimensions=Extent2I(2, 7)),
                           Box2I(corner=Point2I(91, 18), dimensions=Extent2I(2, 9)),
                           Box2I(corner=Point2I(94, 2), dimensions=Extent2I(2, 7)),
                           Box2I(corner=Point2I(94, 18), dimensions=Extent2I(2, 9))]
        defects = self.allDefectsList
        badPixels = [Box2I(corner=Point2I(93, 1), dimensions=Extent2I(1, 12)),
                     Box2I(corner=Point2I(93, 15), dimensions=Extent2I(1, 20)),
                     Box2I(corner=Point2I(91, 2), dimensions=Extent2I(2, 2)),
                     Box2I(corner=Point2I(91, 7), dimensions=Extent2I(2, 2)),
                     Box2I(corner=Point2I(94, 2), dimensions=Extent2I(2, 2)),
                     Box2I(corner=Point2I(94, 7), dimensions=Extent2I(2, 2)),
                     Box2I(corner=Point2I(91, 18), dimensions=Extent2I(2, 3)),
                     Box2I(corner=Point2I(91, 24), dimensions=Extent2I(2, 3)),
                     Box2I(corner=Point2I(94, 18), dimensions=Extent2I(2, 3)),
                     Box2I(corner=Point2I(94, 24), dimensions=Extent2I(2, 3))]
        with defects.bulk_update():
            for badBox in badPixels:
                defects.append(badBox)

        self.check_maskBlocks(defects, expectedDefects)

    def test_maskBlocks_y_out_of_order_dm38103(self):
        """A test for maskBlocksIfIntermitentBadPixelsInColumn, y out of order.

        This test is a variant of
        test_maskBlocks_every_other_pixel_bad_greater_than_threshold with
        an extra out-of-y-order bad pixel to trigger DM-38103.
        """
        expectedDefects = [Box2I(corner=Point2I(50, 110), dimensions=Extent2I(1, 31))]
        defects = self.allDefectsList
        badPixels = [Box2I(corner=Point2I(50, 110), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 112), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 114), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 116), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 118), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 120), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 122), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 124), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 126), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 128), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 130), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 132), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 134), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 136), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 138), dimensions=Extent2I(1, 1)),
                     Box2I(corner=Point2I(50, 140), dimensions=Extent2I(1, 1)),
                     # This last point is out of order in y.
                     Box2I(corner=Point2I(50, 100), dimensions=Extent2I(1, 1))]

        # Force defect normalization off in order to trigger DM-38301, because
        # defects.fromFootprintList() which is called by _findHotAndColdPixels
        # does not do normalization.
        defects._bulk_update = True
        for badBox in badPixels:
            defects.append(badBox)
        defects._bulk_update = False

        self.check_maskBlocks(defects, expectedDefects)

    def check_maskBadColumns(self, exp, inputDefects, expectedDefects):
        """A helper function for the tests of
        maskBadColumns.

        """
        config = copy.copy(self.defaultConfig)
        config.badPixelsToFillColumnThreshold = 25
        config.saturatedPixelsToFillColumnThreshold = 5

        task = self.defaultTask
        task.config = config

        defectsWithColumns, count = task.maskBadColumns(exp, inputDefects)

        self.assertEqual(count, len(expectedDefects))

        boxesMeasured = []
        for defect in defectsWithColumns:
            boxesMeasured.append(defect.getBBox())

        for boxInput in expectedDefects:
            self.assertIn(boxInput, boxesMeasured)

        # Check that the code did not mask anything extra by
        # looking in both the input list and "expanded-column" list.
        unionInputExpectedBoxes = []
        for defect in inputDefects:
            unionInputExpectedBoxes.append(defect.getBBox())
        for defect in expectedDefects:
            unionInputExpectedBoxes.append(defect)

        # Check that code doesn't mask more than it is supposed to.
        for boxMeas in boxesMeasured:
            self.assertIn(boxMeas, unionInputExpectedBoxes)

    def test_maskBadColumns_extend_full_columns(self):
        """Test maskBadColumns, extend to full column.
        """
        expectedDefects = [Box2I(corner=Point2I(20, 0), dimensions=Extent2I(1, 51)),
                           Box2I(corner=Point2I(150, 0), dimensions=Extent2I(1, 51)),
                           Box2I(corner=Point2I(50, 153), dimensions=Extent2I(1, 51))]
        defects = self.allDefectsList
        defects.append(Box2I(corner=Point2I(20, 10), dimensions=Extent2I(1, 30)))
        defects.append(Box2I(corner=Point2I(150, 5), dimensions=Extent2I(1, 25)))
        defects.append(Box2I(corner=Point2I(50, 170), dimensions=Extent2I(1, 30)))

        self.check_maskBadColumns(self.flatExp, defects, expectedDefects)

    def test_maskBadColumns_no_extend_partial_columns(self):
        """Test maskBadColumns, do not extend to full column.
        """
        expectedDefects = []
        defects = self.allDefectsList
        defects.append(Box2I(corner=Point2I(20, 10), dimensions=Extent2I(1, 20)))
        defects.append(Box2I(corner=Point2I(150, 5), dimensions=Extent2I(1, 22)))
        defects.append(Box2I(corner=Point2I(50, 170), dimensions=Extent2I(1, 24)))

        self.check_maskBadColumns(self.flatExp, defects, expectedDefects)

    def test_maskBadColumns_extend_saturated_columns(self):
        """Test maskBadColumns, extend saturation to full column.
        """
        exp = self.flatExp.clone()

        mask = afwImage.Mask.getPlaneBitMask("SAT")

        expectedDefects = [Box2I(corner=Point2I(20, 0), dimensions=Extent2I(1, 51)),
                           Box2I(corner=Point2I(150, 0), dimensions=Extent2I(1, 51)),
                           Box2I(corner=Point2I(50, 153), dimensions=Extent2I(1, 51))]
        defects = self.allDefectsList

        # These defects are too small to trigger the former column extension
        # (as tested in test_maskBadColumns_no_extend_partial_columns) but
        # should still trigger the saturation extension code.
        satColumns = [Box2I(corner=Point2I(20, 10), dimensions=Extent2I(1, 5)),
                      Box2I(corner=Point2I(150, 5), dimensions=Extent2I(1, 5)),
                      Box2I(corner=Point2I(50, 170), dimensions=Extent2I(1, 5))]
        for satColumn in satColumns:
            exp.mask[satColumn] |= mask
            defects.append(satColumn)

        self.check_maskBadColumns(exp, defects, expectedDefects)

    def check_dilateSaturatedColumns(self, exp, inputDefects, expectedDefects):
        config = copy.copy(self.defaultConfig)
        config.saturatedColumnDilationRadius = 2

        task = self.defaultTask
        task.config = config

        defectsDilated = task.dilateSaturatedColumns(exp, inputDefects)

        boxesMeasured = []
        for defect in defectsDilated:
            boxesMeasured.append(defect.getBBox())

        for boxInput in expectedDefects:
            self.assertIn(boxInput, boxesMeasured)

        # Check that the code did not mask anything extra by
        # looking in both the input list and "expanded-column" list.
        unionInputExpectedBoxes = []
        for defect in inputDefects:
            unionInputExpectedBoxes.append(defect.getBBox())
        for defect in expectedDefects:
            unionInputExpectedBoxes.append(defect)

        # Check that code doesn't mask more than it is supposed to.
        for boxMeas in boxesMeasured:
            self.assertIn(boxMeas, unionInputExpectedBoxes)

    def test_dilateSaturatedColumns_saturated_column(self):
        exp = self.flatExp.clone()

        mask = afwImage.Mask.getPlaneBitMask("SAT")

        # We include saturated defects hitting the side to ensure we do not
        # have any overflow.
        # The dilation radius is set to 2 pixels.
        expectedDefects = [Box2I(corner=Point2I(20, 5), dimensions=Extent2I(5, 20)),
                           Box2I(corner=Point2I(197, 5), dimensions=Extent2I(3, 10)),
                           Box2I(corner=Point2I(0, 160), dimensions=Extent2I(4, 15))]
        defects = self.allDefectsList

        satColumns = [Box2I(corner=Point2I(22, 5), dimensions=Extent2I(1, 20)),
                      Box2I(corner=Point2I(199, 5), dimensions=Extent2I(1, 10)),
                      Box2I(corner=Point2I(1, 160), dimensions=Extent2I(1, 15))]
        for satColumn in satColumns:
            exp.mask[satColumn] |= mask
            defects.append(satColumn)

        self.check_dilateSaturatedColumns(exp, defects, expectedDefects)

    def test_dilateSaturatedColumns_no_saturated_column(self):
        exp = self.flatExp.clone()

        # These are marked BAD but not saturated.
        mask = afwImage.Mask.getPlaneBitMask("BAD")

        expectedDefects = []
        defects = self.allDefectsList

        satColumns = [Box2I(corner=Point2I(22, 5), dimensions=Extent2I(1, 20)),
                      Box2I(corner=Point2I(199, 5), dimensions=Extent2I(1, 10)),
                      Box2I(corner=Point2I(1, 160), dimensions=Extent2I(1, 15))]
        for satColumn in satColumns:
            exp.mask[satColumn] |= mask
            defects.append(satColumn)

        self.check_dilateSaturatedColumns(exp, defects, expectedDefects)

    def test_defectVampirePixels(self):
        config = copy.copy(self.defaultConfig)
        # We set configs to mask vampire pixels
        config.doVampirePixels = True
        # We choose small radius to get a only 3 bbox to check
        config.radiusVampirePixels = 1
        # This is the threshold type that is actually used
        # for defects search in flats
        config.thresholdType = 'VALUE'
        # Flat mock has higher pixel values than real flatBootstrap
        config.thresholdVampirePixels = 2550.

        task = self.defaultTask
        task.config = config

        exp = self.flatExp.clone()

        # We set one bright pixel to test the vampire pixel masking
        yVampirePixel = 130
        xVampirePixel = 50
        exp.image.array[yVampirePixel, xVampirePixel] = 2600.

        # Find usual hot and pixels as well as the bright defect
        defects = task._findHotAndColdPixels(exp)

        # Make bright defect BBox
        vampireBBox = [Box2I(corner=Point2I(50, 129), dimensions=Extent2I(1, 3)),
                       Box2I(corner=Point2I(49, 130), dimensions=Extent2I(1, 1)),
                       Box2I(corner=Point2I(51, 130), dimensions=Extent2I(1, 1))]
        # Test that the BBox is within the defects measured
        boxesMeasured = []
        for defect in defects:
            boxesMeasured.append(defect.getBBox())
        for expectedBBox in vampireBBox:
            self.assertIn(expectedBBox, boxesMeasured)

    def test_defectFindingAllSensor(self):
        config = copy.copy(self.defaultConfig)
        config.nPixBorderLeftRight = 0
        config.nPixBorderUpDown = 0

        task = self.defaultTask
        task.config = config

        defects = task._findHotAndColdPixels(self.flatExp)

        allBBoxes = self.darkBBoxes + self.brightBBoxes

        boxesMeasured = []
        for defect in defects:
            boxesMeasured.append(defect.getBBox())

        for expectedBBox in allBBoxes:
            self.assertIn(expectedBBox, boxesMeasured)

    def test_defectFindingEdgeIgnore(self):
        config = copy.copy(self.defaultConfig)
        config.nPixBorderUpDownE2V = 1
        config.nPixBorderUpDownITL = 1
        config.nPixBorderLeftRightE2V = 7
        config.nPixBorderLeftRightITL = 7
        task = self.defaultTask
        task.config = config

        expE2V = self.flatExp.clone()
        expITL = self.flatExp.clone()

        testDetector = expE2V.getDetector()
        e2vDetector = testDetector.rebuild()
        e2vDetector.setPhysicalType("E2V")
        expE2V.setDetector(e2vDetector.finish())

        defects = task._findHotAndColdPixels(expE2V)

        shouldBeFound = self.darkBBoxes[self.noEdges] + self.brightBBoxes[self.noEdges]

        boxesMeasured = []
        for defect in defects:
            boxesMeasured.append(defect.getBBox())

        for expectedBBox in shouldBeFound:
            self.assertIn(expectedBBox, boxesMeasured)

        shouldBeMissed = self.darkBBoxes[self.onlyEdges] + self.brightBBoxes[self.onlyEdges]
        for boxMissed in shouldBeMissed:
            self.assertNotIn(boxMissed, boxesMeasured)

        testDetector = expITL.getDetector()
        itlDetector = testDetector.rebuild()
        itlDetector.setPhysicalType("ITL")
        expITL.setDetector(itlDetector.finish())

        defects = task._findHotAndColdPixels(expITL)

        shouldBeFound = self.darkBBoxes[self.noEdges] + self.brightBBoxes[self.noEdges]

        boxesMeasured = []
        for defect in defects:
            boxesMeasured.append(defect.getBBox())

        for expectedBBox in shouldBeFound:
            self.assertIn(expectedBBox, boxesMeasured)

        shouldBeMissed = self.darkBBoxes[self.onlyEdges] + self.brightBBoxes[self.onlyEdges]
        for boxMissed in shouldBeMissed:
            self.assertNotIn(boxMissed, boxesMeasured)

    def valueThreshold(self, fileType, saturateAmpInFlat=False):
        """Helper function to loop over flats and darks
        to test thresholdType = 'VALUE'."""
        config = copy.copy(self.defaultConfig)
        config.thresholdType = 'VALUE'
        task = self.defaultTask
        task.config = config

        for amp in self.flatExp.getDetector():
            if amp.getName() == 'C:0,0':
                regionC00 = amp.getBBox()

        if fileType == 'dark':
            exp = self.darkExp
            shouldBeFound = self.brightBBoxes[self.noEdges]
        else:
            exp = self.flatExp
            if saturateAmpInFlat:
                exp.maskedImage[regionC00].image.array[:] = 0.0
                # Amp C:0,0: minimum=(0, 0), maximum=(99, 50)
                x = self.defaultConfig.nPixBorderUpDown
                y = self.defaultConfig.nPixBorderLeftRight
                width, height = regionC00.getEndX() - x, regionC00.getEndY() - y
                # Defects code will mark whole saturated amp as defect box.
                shouldBeFound = [Box2I(corner=Point2I(x, y), dimensions=Extent2I(width, height))]
            else:
                shouldBeFound = self.darkBBoxes[self.noEdges]
                # Change the default a bit so it works for the
                # existing simulated defects.
                task.config.fracThresholdFlat = 0.9

        defects = task._findHotAndColdPixels(exp)

        boxesMeasured = []
        for defect in defects:
            boxesMeasured.append(defect.getBBox())

        for expectedBBox in shouldBeFound:
            self.assertIn(expectedBBox, boxesMeasured)

    def test_valueThreshold(self):
        for fileType in ['dark', 'flat']:
            self.valueThreshold(fileType)
        # stdDev = 0.0
        self.valueThreshold('flat', saturateAmpInFlat=True)

    def test_pixelCounting(self):
        """Test that the number of defective pixels identified is as expected.
        """
        itlDetector = self.flatExp.getDetector().rebuild()
        itlDetector.setPhysicalType("ITL")
        self.flatExp.setDetector(itlDetector.finish())

        config = copy.copy(self.defaultConfig)
        config.nPixBorderUpDownITL = 0
        config.nPixBorderLeftRightITL = 0

        task = self.defaultTask
        task.config = config
        defects = task._findHotAndColdPixels(self.flatExp)

        defectArea = 0
        for defect in defects:
            defectArea += defect.getBBox().getArea()

        # The columnar code will cover blocks of a column with
        # on-and-off pixels, thus creating more bad pixels that what
        # initially placed in self.brightDefects and self.darkDefects.
        # Thus, defectArea should be >= crossCheck.
        crossCheck = 0
        for x, y, sx, sy in self.brightDefects:
            crossCheck += sx*sy
        for x, y, sx, sy in self.darkDefects:
            crossCheck += sx*sy

        # Test the result of _nPixFromDefects()
        # via two different ways of calculating area.
        self.assertEqual(defectArea, task._nPixFromDefects(defects))
        # defectArea should be >= crossCheck
        self.assertGreaterEqual(defectArea, crossCheck)

    def test_getNumGoodPixels(self):
        """Test the the number of pixels in the image not masked is as
        expected.
        """
        testImage = self.flatExp.clone()
        mi = testImage.maskedImage

        imageSize = testImage.getBBox().getArea()
        nGood = self.defaultTask._getNumGoodPixels(mi)

        self.assertEqual(imageSize, nGood)

        NODATABIT = mi.mask.getPlaneBitMask("NO_DATA")

        noDataBox = Box2I(Point2I(31, 49), Extent2I(3, 6))
        testImage.mask[noDataBox] |= NODATABIT

        self.assertEqual(imageSize - noDataBox.getArea(), self.defaultTask._getNumGoodPixels(mi))
        # check for misfire; we're setting NO_DATA here, not BAD
        self.assertEqual(imageSize, self.defaultTask._getNumGoodPixels(mi, 'BAD'))

        testImage.mask[noDataBox] ^= NODATABIT  # XOR to reset what we did
        self.assertEqual(imageSize, nGood)

        BADBIT = mi.mask.getPlaneBitMask("BAD")
        badBox = Box2I(Point2I(85, 98), Extent2I(4, 7))
        testImage.mask[badBox] |= BADBIT

        self.assertEqual(imageSize - badBox.getArea(), self.defaultTask._getNumGoodPixels(mi, 'BAD'))

    def test_edgeMasking(self):
        """Check that the right number of edge pixels are masked by
        _setEdgeBits().
        """
        config = cpPipe.MeasureDefectsTask.ConfigClass()

        testImage = self.flatExp.clone()
        testDetector = testImage.getDetector()
        mi = testImage.maskedImage

        self.assertEqual(countMaskedPixels(mi, 'EDGE'), 0)

        # Test for default CCD mock
        config.nPixBorderLeftRight = 3
        config.nPixBorderUpDown = 4
        task = self.defaultTask
        task.config = config
        task._setEdgeBits(mi)

        hEdge = config.nPixBorderLeftRight
        vEdge = config.nPixBorderUpDown
        xSize, ySize = mi.getDimensions()

        nEdge = xSize*vEdge*2 + ySize*hEdge*2 - hEdge*vEdge*4
        self.assertEqual(countMaskedPixels(mi, 'EDGE'), nEdge)

        # Test for E2V CCD (need to reset the test image)
        testImage = self.flatExp.clone()
        testDetector = testImage.getDetector()

        e2vDetector = testDetector.rebuild()
        e2vDetector.setPhysicalType("E2V")
        testImage.setDetector(e2vDetector.finish())
        config.nPixBorderLeftRightE2V = 2
        config.nPixBorderUpDownE2V = 1
        mi = testImage.maskedImage
        task._setEdgeBits(mi, detectorType=testImage.getDetector().getPhysicalType())

        hEdge = config.nPixBorderLeftRightE2V
        vEdge = config.nPixBorderUpDownE2V
        xSize, ySize = mi.getDimensions()

        nEdge = xSize*vEdge*2 + ySize*hEdge*2 - hEdge*vEdge*4
        self.assertEqual(countMaskedPixels(mi, 'EDGE'), nEdge)

        # Test for ITL CCD
        testImage = self.flatExp.clone()
        testDetector = testImage.getDetector()

        itlDetector = testDetector.rebuild()
        itlDetector.setPhysicalType("ITL")
        testImage.setDetector(itlDetector.finish())
        config.nPixBorderLeftRightITL = 5
        config.nPixBorderUpDownITL = 6
        mi = testImage.maskedImage
        task._setEdgeBits(mi, detectorType=testImage.getDetector().getPhysicalType())

        hEdge = config.nPixBorderLeftRightITL
        vEdge = config.nPixBorderUpDownITL
        xSize, ySize = mi.getDimensions()

        nEdge = xSize*vEdge*2 + ySize*hEdge*2 - hEdge*vEdge*4
        self.assertEqual(countMaskedPixels(mi, 'EDGE'), nEdge)

    def test_badImage(self):
        """Check that fully-bad images do not fail.
        """
        testImage = self.flatExp.clone()
        testImage.image.array[:, :] = 125000

        config = copy.copy(self.defaultConfig)
        # Do not exclude any pixels, so the areas match.
        config.nPixBorderUpDown = 0
        config.nPixBorderLeftRight = 0

        task = self.defaultTask
        task.config = config
        defects = task._findHotAndColdPixels(testImage)

        defectArea = 0
        for defect in defects:
            defectArea += defect.getBBox().getArea()
        self.assertEqual(defectArea, testImage.getBBox().getArea())

    def test_e2vMidline(self):
        """Test handling of E2V midline."""

        class MockE2VAmp:
            def __init__(self, name, bbox):
                self._name = name
                self._bbox = bbox

            def getName(self):
                return self._name

            def getBBox(self):
                return self._bbox

            def __repr__(self):
                return f"MockE2VAmp({self._name})"

        class MockE2VDetector(list):
            def __init__(self):
                amps = []
                for i in range(8):
                    name = f"C1{i}"
                    bbox = Box2I(corner=Point2I(i*512, 2002), dimensions=Extent2I(512, 2002))
                    amps.append(MockE2VAmp(name, bbox))
                for i in reversed(range(8)):
                    name = f"C0{i}"
                    bbox = Box2I(corner=Point2I(i*512, 0), dimensions=Extent2I(512, 2002))
                    amps.append(MockE2VAmp(name, bbox))

                super().__init__(amps)

            def getBBox(self):
                return Box2I(corner=Point2I(0, 0), dimensions=Extent2I(4096, 4004))

            def getPhysicalType(self):
                return "E2V"

        class MockE2VExposure(afwImage.ExposureF):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)

            def setDetector(self, detector):
                self._detector = detector

            def getDetector(self):
                return self._detector

        detector = MockE2VDetector()
        flat = MockE2VExposure(detector.getBBox())
        flat.setDetector(detector)
        flat.metadata["IMGTYPE"] = "FLAT"
        visitInfo = afwImage.VisitInfo(exposureTime=10.0, darkTime=10.0)
        flat.info.setVisitInfo(visitInfo)

        flat.mask.array[:, :] = 0

        rng = np.random.RandomState(0)

        # Make a flat, and make a very dark midline.
        flat.image.array[:, :] = rng.normal(1.0, 0.01, flat.image.array.shape)
        flat.image.array[2001, :] = 0.0
        flat.image.array[2002, :] = 0.0

        # First test that with midline checking off it is masked.
        config = cpPipe.MeasureDefectsTask.ConfigClass()
        config.thresholdType = "VALUE"
        config.fracThresholdFlat = 0.9
        config.e2vMidlineBreakNRow = 0
        task = cpPipe.MeasureDefectsTask(config=config)

        defects = task._findHotAndColdPixels(flat)

        # There should be 16 defects (one for each amp).
        self.assertEqual(len(defects), len(detector))

        flat.mask.array[:, :] = 0
        for defect in defects:
            flat.mask[defect.getBBox()].array |= 1

        np.testing.assert_array_equal(flat.mask.array[2001, :], 1)
        np.testing.assert_array_equal(flat.mask.array[2002, :], 1)

        # Test again *ignoring* the midline.
        config = cpPipe.MeasureDefectsTask.ConfigClass()
        config.thresholdType = "VALUE"
        config.fracThresholdFlat = 0.9
        config.e2vMidlineBreakNRow = 1
        task = cpPipe.MeasureDefectsTask(config=config)

        flat.mask.array[:, :] = 0
        defects = task._findHotAndColdPixels(flat)

        self.assertEqual(len(defects), 0)

        # Test again *requiring* the midline mask.
        config = cpPipe.MeasureDefectsTask.ConfigClass()
        config.thresholdType = "VALUE"
        config.fracThresholdFlat = 0.9
        config.e2vMidlineBreakNRow = 1
        config.e2vMidlineBreakOption = "MASK"
        task = cpPipe.MeasureDefectsTask(config=config)

        flat.mask.array[:, :] = 0
        flat.image.array[:, :] = rng.normal(1.0, 0.01, flat.image.array.shape)

        defects = task._findHotAndColdPixels(flat)

        # There should be 16 defects (one for each amp).
        self.assertEqual(len(defects), len(detector))

        flat.mask.array[:, :] = 0
        for defect in defects:
            flat.mask[defect.getBBox()].array |= 1

        np.testing.assert_array_equal(flat.mask.array[2001, :], 1)
        np.testing.assert_array_equal(flat.mask.array[2002, :], 1)

    def test_chooseBest(self):
        """Test that defects from the image with the most inputs are chosen.
        """
        task = cpPipe.MeasureDefectsCombinedTask()
        camera = isrMock.IsrMock().getCamera()
        defects = []
        with tempfile.TemporaryDirectory() as directory:
            for nInput in (2, 8, 5):
                exposure = self.flatExp.clone()
                for i in range(nInput):
                    exposure.metadata[f"CPP_INPUT_{i}"] = i
                    exposure.metadata[f"CPP_INPUT_DATE_{i}"] = "2026-01-01T00:00:00"
                    exposure.metadata[f"CPP_INPUT_EXPT_{i}"] = 1.0
                measured = task.run(exposure, camera=camera).outputDefects
                filename = measured.writeFits(os.path.join(directory, f"defects{nInput}.fits"))
                defects.append(type(measured).readFits(filename))
        for inputs in (defects, defects[::-1], defects[1:]):
            self.assertIs(cpPipe.MergeDefectsCombinedTask.chooseBest(inputs), defects[1])

    def test_flatGradient(self):
        """Test handling of a strong gradient."""
        mock = ipIsr.IsrMockLSST()
        camera = mock.getCamera()
        detector = camera[10]

        # Create a flat with a strong gradient.
        flat = afwImage.ExposureF(detector.getBBox())
        flat.setDetector(detector)

        xx = np.arange(flat.image.array.shape[1], dtype=np.float64)
        yy = np.arange(flat.image.array.shape[0], dtype=np.float64)
        x, y = np.meshgrid(xx, yy)
        x = x.ravel()
        y = y.ravel()

        transform = detector.getTransform(lsst.afw.cameraGeom.PIXELS, lsst.afw.cameraGeom.FOCAL_PLANE)
        xy = np.vstack((x, y))
        xf, yf = np.vsplit(transform.getMapping().applyForward(xy), 2)
        xf = xf.ravel()
        yf = yf.ravel()

        radius = np.sqrt(xf**2. + yf**2.)
        radialNodes = np.linspace(radius.min(), radius.max(), 4)
        radialValues = [1.0, 0.8, 0.5, 0.3]
        spl = Akima1DInterpolator(radialNodes, radialValues, method="akima")

        value = spl(np.clip(radius, radialNodes[0], radialNodes[-1]))
        flat.image.array[:, :] = value.reshape(flat.image.array.shape)

        visitInfo = afwImage.VisitInfo(exposureTime=10.0, darkTime=10.0)
        flat.info.setVisitInfo(visitInfo)

        # Change all the gains.
        rng = np.random.RandomState(seed=12345)
        gains = rng.uniform(low=1.5, high=2.5, size=len(detector))

        for i, amp in enumerate(detector):
            flat[amp.getBBox()].image.array /= gains[i]

        # Look for defects with default settings; there should be some
        # (which we don't want).

        config = cpPipe.MeasureDefectsTask.ConfigClass()
        config.thresholdType = "VALUE"
        config.fracThresholdFlat = 0.9

        task1 = cpPipe.MeasureDefectsTask(config=config)
        defects1 = task1.run(flat, camera).outputDefects

        # There are almost 200 defects here, but we're just checking that
        # there are some false defects.
        self.assertGreater(len(defects1), 10)

        # Turn on amp gradient fitting with special configs for small
        # test amplifiers.
        config.fitAmpGradient = True
        config.ampGradientBinFactor = 2
        config.ampGradientBoundarySize = 0

        task2 = cpPipe.MeasureDefectsTask(config=config)
        defects2 = task2.run(flat, camera).outputDefects

        # Check that there are no false defects.
        self.assertEqual(len(defects2), 0)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
