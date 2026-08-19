# -*- coding: utf-8 -*-
"""
Created on Fri Jun 19 21:04:53 2026

@author: joshs
"""

from pathlib import Path
import os
import numpy as np 
import math

os.chdir(Path(__file__).parent)

workingDirectory = "workingDirectory.txt"
with open(workingDirectory, "r") as f:
    simDir = Path(f.read())

# Input variables
# --------------------------------------------------------------------------- #
fileName = str(simDir / "MaterialInput.txt") 
constants = np.loadtxt(fileName, dtype=float)

Nx = 7 
Nz = 11
N = 10

Wx = 9.0 / Nx 
Wz = 90.0 / Nz 

X = 18.69
Y = 19.613
Z = 41

plateIDs = [[1, 2], [1, 2, 25, 26, 27], [25, 26, 27]]

resolution = 10
# --------------------------------------------------------------------------- #


# Functions
# --------------------------------------------------------------------------- #
def function(x, y, z, constants):
    a = constants[0] 
    b = constants[1] 
    c = constants[2] 
    d = constants[3] 
    
    E =  a * (1 - (1-(x/X)**15)**(1/2)) + b * (1 - (1-(y/Y)**25)**(1/2)) + c * (1-(z/Z)**2)**(1/2) + d
    
    #E = a * x/X + b * y/Y + c / np.cos(np.pi*z/Z) + d 
    return E 

def closest(lst, value):
    return min(lst, key=lambda x: abs(x - value))

def grid_to_string(grid):
    return "\n".join(" ".join(row) for row in grid)

# --------------------------------------------------------------------------- #


# Map out fuel plates
# --------------------------------------------------------------------------- #
plate_xyz = [
    ["f1",  14.829,   0.1592, 0],
    ["f2",  14.829,   0.4781, 0],
    ["f3",  14.829,   8.7701, 0],
    ["f4",  14.829,   9.0890, 0],
    ["f5",  14.829,   9.4079, 0],
    ["f6",  14.829,   9.7268, 0],
    ["f7",   4.943,  18.6561, 0],
    ["f8",   4.943,  18.9750, 0],
    ["f9",   4.943,  19.2939, 0],
    ["f10",  4.943,  19.6128, 0],
]

zoneCoords = [] 
for plate in plate_xyz: 
    grid = np.zeros((Nz, Nx, 3))
    for i in range(Nx):
        for j in range(Nz):
            x = plate[1] + Wx * (i - math.ceil(Nx/2) + 1)
            y = plate[2]
            z = plate[3] + Wz * (j - math.ceil(Nz/2) + 1) 
            grid[j][i] = [x, y, z]
    zoneCoords.append(grid)

# --------------------------------------------------------------------------- #


# Assign enrichment to each zone
# --------------------------------------------------------------------------- #
zoneEnrichments = []
for plate in zoneCoords:
    grid = np.zeros((Nz, Nx))
    for i in range(Nx):
        for j in range(Nz):
            coords = plate[j][i]
            enrichment = function(coords[0], coords[1], coords[2], constants)
            grid[j][i] = enrichment
    zoneEnrichments.append(grid)

# --------------------------------------------------------------------------- #


# Assign label to each zone
# --------------------------------------------------------------------------- #
eMin = np.min(zoneEnrichments)
eMax = np.max(zoneEnrichments)
if eMax > 97.3: 
    print("ERROR: maximum enrichment over 97.3%")
    eMax = 97.3
if eMin < 0 :
    print("ERROR: maximum enrichment under 0%")
    Emin = 1
enrichments = np.linspace(eMin, eMax, resolution)

zoneLabels = [] 
zoneCounts = np.zeros(resolution)
for plate in zoneEnrichments: 
    grid = np.empty((Nz, Nx), dtype=object)
    for i in range(Nx):
        for j in range(Nz): 
            idx = np.argmin(np.abs(np.array(enrichments) - plate[j][i]))
            grid[j][i] = f"z{idx+1}"
            zoneCounts[idx] += 1 
            
    zoneLabels.append(grid)
    
# --------------------------------------------------------------------------- #


# Write out material cards
# --------------------------------------------------------------------------- #
fileName = str(simDir / "Materials.txt") 

with open(fileName, "w") as mat: 
    for i in range(resolution): 
        text = f"""
mat fuelmeat{i+1} -7.90 burn 1
 92235.06c  {enrichments[i]:.3f}  
 92238.06c  {100 - enrichments[i]:.3f}    
 8016.06c 200.100    
 40090.06c 173.350    
 40091.06c  37.670    
 40092.06c  57.580    
 40094.06c  58.540    
 40096.06c   9.428    
"""
        mat.write(text)
# --------------------------------------------------------------------------- #


# Write out geometry cards
# --------------------------------------------------------------------------- #
fileName = str(simDir / "Geometry.txt") 


with open(fileName, "w") as mat: 
    
    text = """
surf s_subzone cuboid -0.6429 0.6429 -0.025 0.025 -4.0910 4.0910      
"""
    mat.write(text)
    
    
    for j in range(resolution):
        i = j + 1
        text = f"""
cell fuel_subzone{i} z{i} fuelmeat{i} -s_subzone 
div fuelmeat{i} sep 1
"""
        mat.write(text)
        
    for j in range(N):
        grid = zoneLabels[j]
        i = j + 1 
        text = text = f"""
lat p{i} 11 0.0 0.0 0.0 7 1 11 1.28572 0.3189 8.18182
{grid_to_string(grid)}
cell f{i}_fuel        f{i} fill p{i}    -s_fuel
cell f{i}_clad        f{i} zircalloy4   -s_clad     s_fuel
cell f{i}_coolant     f{i} coolant      -s_coolant  s_clad
cell f{i}_side_plate  f{i} zircalloy4   -s_side_plate   s_coolant
cell f{i}_spacing     f{i} coolant      -s_spacing  s_side_plate

"""
        mat.write(text)
        
    text = """
% Fuel Lattice
lat a1 11 0.0 0.0 0.0 1 31 1 9.886 0.31892 90.0
f0 f0 f0 f0 2 f0 f0 f0 f0 f0 f0 2 f0 f0 f0 f0 f0 f0 f0 2 f0 f0 f0 f0 f0 f0 2 f0 f0 f0 f0

% Fuel Lattice
lat a2 11 0.0 0.0 0.0 1 31 1 9.886 0.31892 90.0
f1 f2 f0 f0 2 f0 f0 f0 f0 f0 f0 2 f0 f0 f0 f0 f0 f0 f0 2 f0 f0 f0 f0 f0 f0 2 f3 f4 f5 f6

% Fuel Lattice
lat a3 11 0.0 0.0 0.0 1 31 1 9.886 0.31892 90.0
f0 f0 f0 f0 2 f0 f0 f0 f0 f0 f0 2 f0 f0 f0 f0 f0 f0 f0 2 f0 f0 f0 f0 f0 f0 2 f7 f8 f9 f10  
"""
    
    mat.write(text)
# --------------------------------------------------------------------------- #


# Print Out
# --------------------------------------------------------------------------- #
print(f"""
      eMax = {eMax:.1f}
      eMin = {eMin:.1f}
      enrichment zones:
      {" ".join(f"{x:.1f}" for x in enrichments)}
      zone counts:
      {" ".join(f"{x:.1f}" for x in zoneCounts)}
      """)


# Write out depletion zone numbers to be read by depletionWrtier
# --------------------------------------------------------------------------- #

fileName = str(simDir / "ZoneCounts.txt") 
np.savetxt(fileName, zoneCounts, fmt="%d")



















