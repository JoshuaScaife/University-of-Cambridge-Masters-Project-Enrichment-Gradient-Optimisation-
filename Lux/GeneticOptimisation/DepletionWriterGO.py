# -*- coding: utf-8 -*-
"""
Created on Mon Jun  1 17:43:01 2026

@author: joshs
"""

from pathlib import Path
import os
import numpy as np 

os.chdir(Path(__file__).parent)

workingDirectory = "workingDirectory.txt"
with open(workingDirectory, "r") as f:
    simDir = Path(f.read())

fileName = str(simDir / "ZoneCounts.txt") 
specialPlateN = 10
zoneCounts = np.loadtxt(fileName, dtype=int)

# The large volumes can be aquired by doing a simple mvol test 
# sss2 -omp 10 -checkvolumes 25000000000 input
coolantName = "coolant"
coolantVolume = 2.92364E+4
zircalloy4Name = "zircalloy4"
zircalloy4Volume = 2.21452E+04
berylliumName = "beryllium"
berylliumVolume = 3.99602E+04
fuelName = "fuelmeat"
gdName = "gdpoison"

# Gadolinium and fuel meat volumes should be calculated by hand 
assemblyNumber = 3
gdPlateNumber = 4
fuelPlateNumber = 31 - gdPlateNumber 

symmetry = 1

gdWidth = 4.500 * 2 
gdThickness = 0.01925 * 2
gdLength = 45 * 2 
gdPlateVolume = gdWidth * gdThickness * gdLength
gdNX = 4
gdNY = 4
gdNZ = 4
gdN = gdNX * gdNY * gdNZ
gdTotalVolume = gdPlateVolume * gdPlateNumber * assemblyNumber
gdDepletionVolume = symmetry * gdPlateVolume / gdN
gdZones = gdN * gdPlateNumber * assemblyNumber
 
fuelThickness = 4.500 * 2 
fuelWidth = 0.02500 * 2 
fuelLength = 45 * 2
fuelPlateVolume = fuelThickness * fuelWidth * fuelLength
fuelNX1 = 3
fuelNY1 = 1
fuelNZ1 = 3
fuelN1 = fuelNX1 * fuelNY1 * fuelNZ1
fuelDepletionVolume1 = symmetry * fuelPlateVolume / fuelN1
standardFuelZones = fuelN1 * (fuelPlateNumber * assemblyNumber - specialPlateN)

fuelNX2 = 7
fuelNY2 = 1
fuelNZ2 = 11
fuelN2 = fuelNX2 * fuelNY2 * fuelNZ2
fuelDepletionVolume2 = symmetry * fuelPlateVolume / fuelN2 
fuelPlateTot = assemblyNumber * fuelPlateNumber
specialFuelZones = fuelN2 * specialPlateN 

print(f"""Poison zones:  {gdZones}
    Gd depletion volume: {gdDepletionVolume}
    Standard fuel zones: {standardFuelZones}
    Standard depletion volume: {fuelDepletionVolume1}
    Special fuel zones: {specialFuelZones}
    Special depletion volume: {fuelDepletionVolume2}
    """)


# Write initial data to mvol
fileName = str(simDir / "Mvol.txt")
with open(fileName, "w") as mvol: 
    mvol.write("set mvol \n")
    mvol.write(f"{coolantName} 0 {coolantVolume:1f} \n")
    mvol.write(f"{zircalloy4Name} 0 {zircalloy4Volume:1f} \n")
    mvol.write(f"{berylliumName} 0 {berylliumVolume:1f} \n")
    
    for i in range(1, gdZones+1): 
        mvol.write(f"{gdName} {i} {gdDepletionVolume:5f} \n")   

    for i in range(1, standardFuelZones+1): 
        mvol.write(f"{fuelName} {i} {fuelDepletionVolume1:.5f} \n")
        
    for j in range(len(zoneCounts)): 
        for i in range(1, zoneCounts[j]+1):
            mvol.write(f"{fuelName}{j+1} {i} {fuelDepletionVolume2:.5f} \n")
            
# Write initial data to detectors

fileName = str(simDir / "Detectors.txt")
with open(fileName, "w") as det: 
    
    det.write("det U235Fiss0 dr -8 void \n")
    for i in range(1, standardFuelZones+1): 
        det.write(f"dm {fuelName}z{i}\n")
        
    for j in range(len(zoneCounts)):
        det.write(f"det U235Fiss{j+1} dr -8 void \n")
        for i in range(1, zoneCounts[j]+1):
            det.write(f"dm {fuelName}{j+1}z{i}\n")
    
    det.write("\n")
    det.write("det Gd155Abs dr -2 void \n")
    for i in range(1, gdZones+1): 
        det.write(f"dm {gdName}z{i}\n")










