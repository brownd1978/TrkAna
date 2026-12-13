#
#  Compare track extrapolation with CRV hits in extracted mode
#
import uproot
import awkward as ak
import behaviors
from matplotlib import pyplot as plt
import uproot
import numpy as np
from scipy.optimize import curve_fit
import math
from scipy import special
import SurfaceIds as SID
import TrkDirection as TD
import PDGCodes as PDG
import HistUtil
import h5py

class CompCRV(object):
    def __init__(self,momrange,costrange,minNHits,minFitCon,minTrkQual,index=0,trkdir=TD.Downstream(),pdgcode=PDG.EMinus(),testcharge=False):

