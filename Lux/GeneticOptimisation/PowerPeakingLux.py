# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import serpentTools
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

resolution = 10

Nx1 = 3 
Nz1 = 3

Nx2 = 7 
Nz2 = 11  

BU = [0, 15, 35, 55, 65, 75, 105, 155, 205, 255, 270, 285, 300, 320, 360, 400]
BUSteps = len(BU)
simDir = Path(r"C:\Users\joshs\OneDrive - University of Cambridge\Project\PhaseII\Simulations\FinalDesign\NoGradient\97.3%") 
    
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
    

def MultiPlot(): 
    
    directory = Path(r'C:\Users\joshs\OneDrive - University of Cambridge\Project\PhaseII\Simulations\FinalDesign\NoGradient')
    files = ["97.3%", "85%", "70%", "60%", "50%", "40%"]
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    ax.set_xlabel("Burnup (MWd/kg)")
    ax.set_ylabel("Power Peaking Factor")
    
    for file in files: 
        simDir = Path(str(directory / file))
        ppf = [] 
        for i in range(BUSteps): 
            fileRoot = f"input_det{i}.m"
            fileName = str(simDir / fileRoot) 
            ppf.append(findPPF(fileName))
        
        powerPeaking = max(ppf)
        
        fileRoot = "input_res.m"
        fileName = str(simDir / fileRoot)  
        kMax, kMin, kLeft = findReactivity(fileName)
        
        evaluation = powerPeaking + (kLeft-1)*22
        if kMin < 0.975 :
            evaluation += (0.975 - kMin) * 500 
        
        text = f"{file}, fitness = {evaluation:.4f}"
        ax.plot(BU, ppf, label=text)
    ax.legend()
    
    
    
    files = ["97.3%", "85%", "70%", "60%", "50%", "40%"]
    fig2, ax2 = plt.subplots(1, 1, figsize=(6, 5))
    ax2.set_xlabel("$k_{lim}$")
    ax2.set_ylabel("Fitness")
    
    for file in files: 
        simDir = Path(str(directory / file))
        ppf = [] 
        for i in range(BUSteps): 
            fileRoot = f"input_det{i}.m"
            fileName = str(simDir / fileRoot) 
            ppf.append(findPPF(fileName))
        
        powerPeaking = max(ppf)
        
        fileRoot = "input_res.m"
        fileName = str(simDir / fileRoot)  
        kMax, kMin, kLeft = findReactivity(fileName)
        
        kLimArr = np.linspace(0.95, 1, 50)
        evaluations = [] 
        
        for kLim in kLimArr: 
            evaluation = powerPeaking + (kLeft-1)*22
            if kMin < kLim :
                evaluation += (kLim - kMin) * 500 
            evaluations.append(evaluation)
        
        text = f"{file}, PPF = {powerPeaking:.4f}"
        ax2.plot(kLimArr, evaluations, label=text)
    ax2.legend()


def main(): 
    
    #workingDirectory = "workingDirectory.txt"
    #with open(workingDirectory, "r") as f:
        #simDir = Path(f.read())
    
    ppf = [] 
    for i in range(BUSteps): 
        
        fileRoot = f"input_det{i}.m"
        fileName = str(simDir / fileRoot) 
        ppf.append(findPPF(fileName))
    
    #plotResults(ppf)
    powerPeaking = max(ppf)
    MultiPlot()
    
    
    fileRoot = "input_res.m"
    fileName = str(simDir / fileRoot) 
    kMax, kMin, kLeft = findReactivity(fileName)
    
    return powerPeaking, kMax, kMin, kLeft 

    

if __name__ == "__main__":

    powerPeaking, kMax, kMin, kLeft = main()

    print(f"Maximum factor = {powerPeaking:.4f}")
    print(f"Maximum $k_eff$ = {kMax:.4f}")
    print(f"Minimum $k_eff$ = {kMin:.4f}")
    print(f"Leftover $k_eff$ = {kLeft - 1:.4f}")

    evaluation = powerPeaking + (kLeft-1)*22
    if kMin < 0.95 :
        evaluation += (0.95 - kMin) * 500 
    
    print(evaluation)


 



















