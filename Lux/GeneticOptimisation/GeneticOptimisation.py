# -*- coding: utf-8 -*-
"""
Created on Thu Jun 25 12:52:54 2026

@author: joshs
""" 

import pygad
import numpy as np
import os
from datetime import datetime
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import subprocess
import sys
import PowerPeakingLux
import shutil

os.chdir(Path(__file__).parent)
currentGenResults = []
evalCounter = 0
solutionCache = {}

trackerName = "RunTracker.txt"
with open(trackerName, "r") as f:
    runNumber = int(f.read())
    
workingDirectory = "workingDirectory.txt"

generationNumber = 0   
populationNumber = 0 

# Output filespyt
INDIVIDUALS_FILE_OLD = f"results_individuals_{runNumber-1:02d}.csv" # all the results from the previous run
PREV_RUN_FILE = f"results_last_generation_{runNumber-1:02d}.csv" # the last generation from the previous run
INDIVIDUALS_FILE = f"results_individuals_{runNumber:02d}.csv" # every single evaluation from this run
GENERATIONS_FILE = f"results_generations_{runNumber:02d}.csv" # one summary row per generation for this run
CLEAN_FILE = f"results_individuals_clean_{runNumber:02d}.csv" # cleaned up verstion of each evaluation for this run
LAST_GEN_FILE = f"results_last_generation_{runNumber:02d}.csv" # last generation for this run


def setupRunDirectory():
    global runNumber, INDIVIDUALS_FILE, GENERATIONS_FILE, INDIVIDUALS_FILE_OLD, PREV_RUN_FILE, CLEAN_FILE, LAST_GEN_FILE
    
    BASE_DIR     = Path(__file__).parent
    RUNS_DIR     = BASE_DIR / "Runs"
    
    """Create the directory for this run and return file paths."""
    runDir = RUNS_DIR / f"Run{runNumber:02d}"
    runDirOld = RUNS_DIR / f"Run{runNumber-1:02d}"
    runDir.mkdir(parents=True, exist_ok=True)
    
    global INDIVIDUALS_FILE, GENERATIONS_FILE
    INDIVIDUALS_FILE = str(runDir / INDIVIDUALS_FILE)
    GENERATIONS_FILE = str(runDir / GENERATIONS_FILE)
    INDIVIDUALS_FILE_OLD = str(runDirOld / INDIVIDUALS_FILE_OLD)
    PREV_RUN_FILE = str(runDirOld / PREV_RUN_FILE)
    CLEAN_FILE = str(runDir / CLEAN_FILE)
    LAST_GEN_FILE = str(runDir / LAST_GEN_FILE)
    
    print(f"Run {runNumber:02d} — saving to {runDir}")

    return runDir


def setupSimDirectory():
    global populationNumber, generationNumber
    
    """Create and return the directory for a single simulation."""
    simDir = runDir / f"sim_{generationNumber:02d}_{populationNumber:02d}"
    simDir.mkdir(parents=True, exist_ok=True)
    
    with open(workingDirectory, "w") as f:
        f.write(str(simDir)) 
        
    populationNumber += 1
    
    return simDir


def logIndividual(generation, solutionIdx, pygadIdx, solution, simResult, fitness):
    
    row = {
        "timestamp":    datetime.now().isoformat(timespec="seconds"),
        "generation":   generation,
        "individual":   solutionIdx,   # our counter — never blank
        "pygad_idx":    pygadIdx,      # PyGAD's index — blank for offspring
        "x1":           round(solution[0], 6),
        "x2":           round(solution[1], 6),
        "x3":           round(solution[2], 6),
        "x4":           round(solution[3], 6),
        "sim_result":   round(simResult, 6),
        "fitness":      round(fitness, 6),
    }
    write_header = not os.path.exists(INDIVIDUALS_FILE)
    with open(INDIVIDUALS_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def logGeneration(generation, populationResults):

    row = {
        "timestamp":  datetime.now().isoformat(timespec="seconds"),
        "generation": generation,
        "best":       round(min(populationResults), 6),
        "worst":      round(max(populationResults), 6),
        "mean":       round(sum(populationResults) / len(populationResults), 6),
        "std":        round((sum((x - sum(populationResults) / len(populationResults))**2 
                        for x in populationResults) / len(populationResults))**0.5, 6),
    }
    write_header = not os.path.exists(GENERATIONS_FILE)
    with open(GENERATIONS_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def function(solution, simDir):
    global populationNumber
      
    np.savetxt(str(Path(simDir) / "MaterialInput.txt"), solution, fmt="%.6f")
    
    total = solution[0] + solution[1] + solution[2] + solution[3] 
    if total < 0 or total > 97.3:  
        print(f"Invalid enrichement total: {total}")
        return 100 

    subprocess.run([sys.executable, "MaterialWriterGO.py"], check=True)
    subprocess.run([sys.executable, "DepletionWriterGO.py"], check=True)
    
    script_dir = Path(__file__).resolve().parent
    shutil.copy2(script_dir / "input", Path(simDir) / "input")

    subprocess.run(["sss2", "input", "-omp", "28"], cwd=Path(simDir), check=True)

    powerPeaking, kMax, kMin, kLeft = PowerPeakingLux.main()
    
    evaluation = powerPeaking + (kLeft-1)*22 
    if kMin < 0.975 :
        evaluation += (0.975 - kMin) * 500 
    
    return evaluation


def fitnessFunction(gaInstance, solution, solutionIdx):
    global currentGenResults, evalCounter, solutionCache

    # Create a hashable key from the solution values
    key = tuple(round(v, 6) for v in solution)
    simDir = setupSimDirectory()

    if key in solutionCache:
        currentGenResults.append(-solutionCache[key])  # fitness is -simResult, so negate it back
        return solutionCache[key]

    simResult = function(solution, simDir)
    fitness = -simResult

    logIndividual(
        generation=gaInstance.generations_completed,
        solutionIdx=evalCounter,
        pygadIdx=solutionIdx,
        solution=solution,
        simResult=simResult,
        fitness=fitness,
    )

    evalCounter += 1
    currentGenResults.append(simResult)
    solutionCache[key] = fitness

    return fitness


def onFitness(gaInstance, fitnessValues):
    global generationNumber, populationNumber
    generationNumber += 1
    populationNumber = 0 
    
    return
 
    
def onGeneration(gaInstance):
    global currentGenResults 
    
    gen = gaInstance.generations_completed
    bestSol, bestFitness, _ = gaInstance.best_solution()
 
    # Write generation summary
    logGeneration(gen, currentGenResults)
    currentGenResults = []   # reset for next generation
 
    lastGeneration()
    
    print(
        f"Gen {gen:03d} | "
        f"best sim_result = {-bestFitness:.4f} | "
        f"solution = [{', '.join(f'{v:.3f}' for v in bestSol)}]"
    ) 
    
    return


def cleanIndividuals(nElites=2):
    global runNumber 

    if not os.path.exists(INDIVIDUALS_FILE):
        print(f"No individuals file found: {INDIVIDUALS_FILE}")
        return

    with open(INDIVIDUALS_FILE, newline="") as f:
        rows = list(csv.DictReader(f))

    # Keep only rows with a pygad_idx, and deduplicate within each generation
    # in case PyGAD evaluates the same slot twice
    numberedRows = []
    seen = set()
    for r in rows:
        if r['pygad_idx'] == '':
            continue
        key = (int(r['generation']), int(r['pygad_idx']))
        if key in seen:
            continue
        seen.add(key)
        numberedRows.append(r)

    generations = sorted(set(int(r['generation']) for r in numberedRows))
    cleanRows = []

    for gen in generations:

        if gen == 0:
            popRows = [r for r in rows if int(r['generation']) == gen
                       and r['pygad_idx'] != '']
        else:
            offspring = [r for r in rows if int(r['generation']) == gen
                         and r['pygad_idx'] not in ('', '0', '1')]

            priorRows = [r for r in rows if int(r['generation']) < gen
                         and r['pygad_idx'] != '']
            priorRows.sort(key=lambda r: float(r['sim_result']))

            elites = []
            seen = set()
            for r in priorRows:
                key = (r['x1'], r['x2'], r['x3'], r['x4'])
                if key not in seen:
                    seen.add(key)
                    elites.append(r)
                if len(elites) == nElites:
                    break

            popRows = elites + offspring

        for i, r in enumerate(popRows):
            newRow = r.copy()
            newRow['individual'] = i
            newRow['generation'] = gen    # ← ensure generation label is correct
            cleanRows.append(newRow)

    if not cleanRows:
        print("No data found to clean.")
        return

    with open(CLEAN_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cleanRows[0].keys())
        writer.writeheader()
        writer.writerows(cleanRows)

    generations_found = sorted(set(int(r['generation']) for r in cleanRows))
    counts = {g: sum(1 for r in cleanRows if int(r['generation']) == g)
              for g in generations_found}

    print("─" * 50)
    print(f"Clean population saved to {CLEAN_FILE}")
    print(f"  Generations: {len(generations_found)-1}")
    print(f"  Total rows: {len(cleanRows)}")
    print("─" * 50)


    incomplete = {g: n for g, n in counts.items() if n != 20}
    if incomplete:
        print(f"  WARNING — generations without exactly 20 members: {incomplete}")
    else:
        print(f"  All generations have exactly 20 members ✓")


def lastGeneration(nElites=2):
    global runNumber    

    if not os.path.exists(INDIVIDUALS_FILE):
        print(f"No individuals file found: {INDIVIDUALS_FILE}")
        return

    with open(INDIVIDUALS_FILE, newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("No data found.")
        return

    lastGen = max(int(row["generation"]) for row in rows)

    lastGenRows = [r for r in rows if int(r["generation"]) == lastGen
                   and r["pygad_idx"] not in ("", "0", "1")]

    allRows = sorted(rows, key=lambda r: float(r["sim_result"]))
    elites = []
    seen = set()
    for r in allRows:
        key = (r["x1"], r["x2"], r["x3"], r["x4"])
        if key not in seen:
            seen.add(key)
            elites.append(r)
        if len(elites) == nElites:
            break

    fullPop = elites + lastGenRows

    with open(LAST_GEN_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fullPop[0].keys())
        writer.writeheader()
        writer.writerows(fullPop)

    print(f"Last generation ({lastGen}) saved to {LAST_GEN_FILE}")
    print(f"  Offspring in gen {lastGen}: {len(lastGenRows)}")
    print(f"  Total population:          {len(fullPop)}")
    print(f"  Best sim_result:           {min(float(r['sim_result']) for r in fullPop):.4f}")

    
    return


def loadInitialPopulation():
    global runNumber 
    
    if not os.path.exists(PREV_RUN_FILE):
        print("No last generation file found — starting fresh. \n")
        return None
    
    with open(PREV_RUN_FILE, newline="") as f:
        rows = list(csv.DictReader(f))
    
    population = [[float(r['x1']), float(r['x2']), 
                   float(r['x3']), float(r['x4'])] for r in rows]
    
    print(f"Loaded initial population of {len(population)} from {PREV_RUN_FILE} \n")
    
    return population


def loadCache():
    """Pre-populate the solution cache from previous results so 
    already-evaluated solutions are not re-run."""
    global solutionCache
    
    if not os.path.exists(INDIVIDUALS_FILE_OLD):
        return
    
    with open(INDIVIDUALS_FILE_OLD, newline="") as f:
        rows = list(csv.DictReader(f))
    
    for r in rows:
        key = (round(float(r['x1']), 6),
               round(float(r['x2']), 6),
               round(float(r['x3']), 6),
               round(float(r['x4']), 6))
        solutionCache[key] = float(r['fitness'])
    
    print(f"Cache loaded: {len(solutionCache)} previously evaluated solutions \n")
    
    return


def plotResults(runDir): 
    
    fileName = f"{runDir}/Convergence_Plot{runNumber}"
    
    genData = np.loadtxt(GENERATIONS_FILE, delimiter=",", skiprows=1, usecols=(1,2))
    genGenerations = genData[:, 0]
    genFitness = genData[:, 1]
    
    cleanData = np.loadtxt(CLEAN_FILE, delimiter=",", skiprows=1, usecols=(8))
    cleanFitness = []
    cleanGenerations = [] 
    pop = 20 
    for i in range(0, int(len(cleanData)/pop)):
        cleanFitness.append(min(cleanData[i*pop :(i+1)*pop]))
        cleanGenerations.append(i)

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    
    plt.plot(cleanGenerations, cleanFitness, "k-", label="overall best")
    plt.plot(genGenerations, genFitness, "r--", label="generation best")
    ax.set_xlabel("Generation Number")
    ax.set_ylabel("Best Fitness") 
    ax.legend()
    fig.savefig(fileName)
    
    return


def main(): 
    global runDir 
    
    runDir = setupRunDirectory()
    
    loadCache()
    #initialPop = loadInitialPopulation() 
    
    geneSpace = [
    {"low": -60.0, "high": 0.0},   # x1
    {"low": -60.0, "high": 0.0},   # x2
    {"low": -60.0, "high": 0.0},   # x3
    {"low": 0.0, "high": 97.3},   # x4
    ]
 
    ga = pygad.GA(
        num_generations        = 20,
        #stop_criteria          = "saturate_3", 
        num_parents_mating     = 6,
        fitness_func           = fitnessFunction,
        on_fitness             = onFitness,
        on_generation          = onGeneration,
        sol_per_pop            = 20,
        num_genes              = 4,
        gene_space             = geneSpace,
        keep_elitism           = 2,
        parent_selection_type  = "tournament",
        K_tournament           = 3,
        crossover_type         = "two_points",
        mutation_type          = "random",
        mutation_percent_genes = 20,
        save_solutions         = True, 
        #initial_population     = initialPop, 
    )
 
    print("Results will be saved to:")
    print(f"  {INDIVIDUALS_FILE}  — every individual evaluated")
    print(f"  {GENERATIONS_FILE}  — one summary row per generation")
    print()
     
    ga.run()
    
    cleanIndividuals() 
     
    bestSol, bestFitness, _ = ga.best_solution()
    print()
    print("─" * 50)
    print(f"Best solution:    [{', '.join(f'{v:.4f}' for v in bestSol)}]")
    print(f"Best simResult:  {-bestFitness:.4f}")
    print("Known minimum:    -10.0 at [0.0, 5.0, 5.0, 4.712]")
    print("─" * 50)
    print(f"\nIndividuals log:  {INDIVIDUALS_FILE}")
    print(f"Generations log:  {GENERATIONS_FILE}")
    
    solution, fitness, idx = ga.best_solution()
    print(f"Best x values: {solution}")
    print(f"Best function: {-fitness}")
    print("─" * 50)

    plotResults(runDir) 
       
    with open(trackerName, "w") as f:
        f.write(str(runNumber + 1)) 
    return 

main() 





