# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import serpentTools
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys


resolution = 100

Nx1 = 3 
Nz1 = 3

Nx2 = 11 
Nz2 = 17  

BU = [15, 35, 55, 65, 75, 105, 155, 205, 255, 270, 285, 300, 320, 360, 400]
BUSteps = len(BU)


def findPPF(fileName): 
    maximum = 0
    numerator = 0 
    denominator = 0 
    det = serpentTools.read(fileName)    
    
    for i in range(resolution + 1):    
        d = det.detectors[f"U235Fiss{i}"]
        values = d.tallies
        
        if type(values) != np.float64: 
             
            if i == 0: 
                NxNz = Nx1 * Nz1 
            else: 
                NxNz = Nx2 * Nz2
                 
            numerator += sum(values)
            denominator += len(values)/NxNz
            maximum = max(maximum, np.max(values * NxNz))
        
    mean = numerator / denominator
    ppf = maximum / mean
    return ppf    

def plotResults(ppf):
    
    yVals = ppf 
    
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    ax.plot(BU, yVals)
    ax.set_xlabel("Burnup (MWd/kg)")
    ax.set_ylabel("Power Peaking")
    
    return 


def findReactivity(fileName):
    res = serpentTools.read(fileName)
    imp_keff = res.resdata["impKeff"]
    keff = imp_keff[:,0]
    kMax = max(keff)
    kMin = min(keff)
    kLeft = keff[-1]
    
    return kMax, kMin, kLeft
    
    
    return

def main(simDir): 
    
    simDir = Path(simDir)

    ppf = [] 
    for i in range(BUSteps): 
        
        fileRoot = f"input_det{i}.m"
        fileName = str(simDir / fileRoot) 
        ppf.append(findPPF(fileName))
    
    #plotResults(ppf)
    powerPeaking = max(ppf)
    
    
    fileRoot = "input_res.m"
    fileName = str(simDir / fileRoot)
    kMax, kMin, kLeft = findReactivity(fileName)
    
    return powerPeaking, kMax, kMin, kLeft 


















