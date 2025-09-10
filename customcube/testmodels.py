import os
import time
import random
import pickle
import numpy as np
from copy import deepcopy
from contextlib import nullcontext
from tqdm import tqdm, trange
from enviroment import Cube3
from model import Model
import sys
import json
import matplotlib.pyplot as plt
from cycler import cycler; plt.rcParams["axes.prop_cycle"] = cycler(color=["#000000", "#2180FE", "#EB4275"])
from IPython.display import clear_output

import torch
from torch import nn
os.chdir(os.path.dirname(os.path.abspath(__file__)))
print(torch.__version__)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#device = torch.device('cpu')
print(torch.cuda.is_available())

print(f'device: {device}')
print(f'os.cpu_count(): {os.cpu_count()}')

class TrainConfig:
    def __init__(self, selgoal="default", kdist=0):
        # Training hyperparameters
        self.max_depth = 26
        self.batch_size_per_depth = 1000
        self.num_steps = 4000
        self.learning_rate = 1e-3
        self.INTERVAL_PLOT, self.INTERVAL_SAVE = 100, 1000
        self.ENABLE_FP16 = True

        # Cube configuration
        self.kdistance = kdist
        self.selectedgoal = selgoal
        self.customstate = np.array([3, 3, 5, 0, 0, 3, 2, 5, 2, 4, 4, 5, 2, 1, 5, 3, 2, 5, 0, 3, 1, 0, 2, 5, 0, 3, 5, 0, 1, 4, 1, 3, 1, 4, 0, 4, 1, 5, 1, 4, 4, 0, 3, 4, 2, 3, 1, 1, 2, 5, 2, 2, 4, 0])

        # File paths (moved to __init__ for dynamic handling)
        
        self.customstartingpath = ""
        self.customstartingscrambles = []
        if selgoal != "default" and selgoal !="customstate":
            self.customstartingpath = f'customstartscrambles/{selgoal}scrambles'
        
        
            # Load scrambles when a TrainConfig instance is created
            try:
                with open(self.customstartingpath, 'r') as file:
                    self.customstartingscrambles = [line.rstrip('\n') for line in file]
                print(f"Successfully read {len(self.customstartingscrambles)} scrambles!")
            except FileNotFoundError:
                print("Error: File not found.")
    



class SearchConfig:
    def __init__(self, train_config=None,sgoal="default"):
        self.beam_width = 2**10
        self.ENABLE_FP16 = True
        self.searchgoal = sgoal
        
        # Only use TrainConfig if provided
        self.max_depth = 52  # Default if no TrainConfig
        if train_config:
            self.max_depth = train_config.max_depth * 2


"""
class SearchConfig:
    beam_width = 2**10                      # This controls the trade-off between time and optimality
    max_depth = TrainConfig.max_depth * 2   # Any number above God's Number will do
    ENABLE_FP16 = True                     # Set this to True if you want to solve faster
    # ["default","customstate","pll","oll","onel","cross"]
    
    searchgoal = "cross"
    
"""

trainconfig = TrainConfig()
searchconfig = SearchConfig(trainconfig)









@torch.no_grad()
def beam_search(
        env,
        model,
        beam_width=1024,
        max_depth=searchconfig.max_depth,
        skip_redundant_moves=True,
    ):
    """
    Best-first search algorithm.
    Input:
        env: A scrambled instance of the given environment.
        model: PyTorch model used to predict the next move(s).
        beam_width: Number of top solutions to return per depth.
        max_depth: Maximum depth of the search tree.
        skip_redundant_moves: If True, skip redundant moves.
    Output:
        if solved successfully:
            True, {'solutions':solution path, "num_nodes_generated":number of nodes expanded, "times":time taken to solve}
        else:
            False, None
    """
    model.eval()
    with torch.cuda.amp.autocast(dtype=torch.float16) if searchconfig.ENABLE_FP16 else nullcontext():
        # metrics
        num_nodes_generated, time_0 = 0, time.time()
        candidates = [
            {"state":deepcopy(env.state), "path":[], "value":1.}
        ] # list of dictionaries

        for depth in range(max_depth+1):
            
            #print(candidates)
            # TWO things at a time for every candidate: 1. check if solved & 2. add to batch_x
            batch_x = np.zeros((len(candidates), env.state.shape[-1]), dtype=np.int64)
            for i,c in enumerate(candidates):
                c_path, env.state = c["path"], c["state"]
                if c_path:
                    env.finger_ix(c_path[-1])
                    num_nodes_generated += 1
                    
                    if env.is_solved():
                        # Revert: array of indices => array of notations
                        #print(env.state)
                        c_path = [str(env.moves[i]) for i in c_path]
                        return True, {'solutions':c_path, "num_nodes_generated":num_nodes_generated, "times":time.time()-time_0, "resultstate": np.copy(env.state).tolist()}
                        #return True, {'solutions':c_path, "num_nodes_generated":num_nodes_generated, "times":time.time()-time_0}
                batch_x[i, :] = env.state

            # after checking the nodes expanded at the deepest
            if depth==max_depth:
                #print(env.state)
                #print("Solution not found.")
                #print(num_nodes_generated)
                return False, None

            # make predictions with the trained DNN
            batch_x = torch.from_numpy(batch_x).to(device)
            batch_p = model(batch_x)
            batch_p = torch.nn.functional.softmax(batch_p, dim=-1)
            batch_p = batch_p.detach().cpu().numpy()

            # loop over candidates
            candidates_next_depth = []  # storage for the depth-level candidates storing (path, value, index).
            for i, c in enumerate(candidates):
                c_path = c["path"]
                value_distribution = batch_p[i, :] # output logits for the given state
                value_distribution *= c["value"] # multiply the cumulative probability so far of the expanded path

                for m, value in zip(env.moves_ix_inference, value_distribution): # iterate over all possible moves.
                    # predicted value to expand the path with the given move.

                    if c_path and skip_redundant_moves:
                        if m not in env.moves_ix_available_after[c_path[-1]]:
                            # Two mutually canceling moves
                            continue
                        elif len(c_path) > 1:
                            # if c_path[-2] == c_path[-1] == m:
                            if c_path[-2] == c_path[-1] == m:
                                # Three subsequent moves that could be one
                                continue
                            # elif (
                            #     c_path[-2][0] == m[0] and len(c_path[-2] + m) == 3
                            #     and c_path[-1][0] == env.pairing[m[0]]
                            # ):
                            elif (
                                c_path[-2]//2 == m//2 and c_path[-2]%2 != m%2
                                and c_path[-1]//2 == env.pairing_ix[m//2]
                            ):
                                # Two mutually canceling moves sandwiching an opposite face move
                                continue

                    # add to the next-depth candidates unless 'continue'd.
                    candidates_next_depth.append({
                        'state':deepcopy(c['state']),
                        "path": c_path+[m],
                        "value":value,
                    })

            # sort potential paths by expected values and renew as 'candidates'
            candidates = sorted(candidates_next_depth, key=lambda item: -item['value'])
            # if the number of candidates exceed that of beam width 'beam_width'
            candidates = candidates[:beam_width]



def solution2scramble(solution):
    return [m[0] if m[1] == -1 else m[0] + "'" for m in solution[::-1]]







def main(env,searchconfig,model,name_of_model):

    
    '''
    print(os.getcwd())
    if "DeepCubeA"!=os.getcwd().split("/")[-1]:
        print(os.getcwd())
        if not os.path.exists('DeepCubeA'):
            print("YEEEEE")
            #!git clone -q https://github.com/forestagostinelli/DeepCubeA
            pass
        os.chdir("DeepCubeA")
    print(os.getcwd())
    '''
    # Zielverzeichnis
    target_dir = "DeepCubeA"

    # Prüfen, ob wir schon im DeepCubeA-Ordner sind
    if os.path.basename(os.getcwd()) != target_dir:
        if not os.path.exists(target_dir):
            print(f"{target_dir} existiert nicht.")
            # Optional: Hier könntest du das Repo klonen, falls nötig
            # os.system("git clone https://github.com/forestagostinelli/DeepCubeA")
        os.chdir(target_dir)

    # DeepCubeA-Verzeichnis zu sys.path hinzufügen (für Importe)
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)





    print('### Optimal Solver ###')
    filename = 'data/cube3/test/data_0.pkl'
    with open(filename, 'rb') as f:
        result_Optimal = pickle.load(f)
        
        #print(result_Optimal.keys())
        #print(result_Optimal)
        # Anzahl der Daten halbieren
        num_samples = len(result_Optimal["states"]) // 4

        result_Optimal["states"] = result_Optimal["states"][:num_samples]
        result_Optimal["times"] = result_Optimal["times"][:num_samples]
        result_Optimal["solutions"] = result_Optimal["solutions"][:num_samples]
        result_Optimal["num_nodes_generated"] = result_Optimal["num_nodes_generated"][:num_samples]

        result_Optimal["solution_lengths"] = [len(s) for s in result_Optimal["solutions"]]
        result_Optimal["solution_lengths_count"] = {
            i: result_Optimal["solution_lengths"].count(i)
            for i in range(min(result_Optimal["solution_lengths"]), max(result_Optimal["solution_lengths"]))
        }

        #print('No. of cases:', len(result_Optimal["solution_lengths"]))
        print('No. of cases used:', num_samples)

    print('\n### DeepCubeA ###')
    filename = 'results/cube3/results.pkl'
    with open(filename, 'rb') as f:
        result_DeepCubeA = pickle.load(f)

        print(result_DeepCubeA.keys())
        result_DeepCubeA["solution_lengths"] = [len(s) for s in result_DeepCubeA["solutions"]]
        result_DeepCubeA["solution_lengths_count"] = {
            i: result_DeepCubeA["solution_lengths"].count(i)
            for i in range(min(result_DeepCubeA["solution_lengths"]), max(result_DeepCubeA["solution_lengths"]))
        }

        print('No. of cases:', len(result_DeepCubeA["solution_lengths"]))

    os.chdir("..")


    test_scrambles = [solution2scramble(s) for s in result_Optimal["solutions"]]

    print(f"""Example:\n{result_Optimal["solutions"][0]}\n-> {test_scrambles[0]}""")




    result_ours = {
        "solutions":[],
        "num_nodes_generated":[],
        "times":[],
        #Wenn man auch den gefundenen state speichern will, dann hier und im Beamsearch auskommentieren. Für kdist nicht nötig, ist eh immer ganzer cube
        "resultstate":[]
    }
    for scramble in tqdm(test_scrambles, position=0):
        #PROBLEM: Das benutzt auch reset. Reset erzeugt aber random cube mit kdistance
        # reset and scramble
        #print(env.defaultcube)
        """ env wird ja erstmal resetted. In der reset function ist das so aufgebaut, dass
        erst auf den defaultcube zurückgesetzt wird und dann noch k distance applied wird fürs
        training. Im Training macht das auch sinn, da bekommt man dann einen k distance 5 
        start der dan weiter gescrambled wird. Aber beim solven wollen wir ja immer mit den
        gleichen test cubes arbeiten. dafür braucht man default cube. Denn der scramble der 
        applied wird ist ja vorgegeben. Wenn defaultcube false ist, dann wird ein k distance 5
        cube generated und auf den dann der test scramble applied. deshalb beim testen auf true 
        setzen, dann wird das k distance zeug ignoriert. Änder vermutlich wenig an performancem
        weil die states dann ja auch random sind, aber uniform."""
        env.set_defaultcube(True)
        #print("prereset:",env.state)
        env.reset()
        #print(env.state)
        #print("postreset",env.state)
        env.apply_scramble(scramble)
        #print("postscramble",env.state)
        # solve
        
        success, result = beam_search(env, model)
        if success:
            #cube_state = np.copy(result["resultstate"]).tolist()
            """
            with open("foundcubes.txt", 'a') as out_file:
                out_file.write(str(tuple(cube_state)) + '\n')
            """
            for k in result_ours.keys():
                result_ours[k].append(result[k])
                
        else:
            result_ours["solutions"].append(None)
            #print("NO")

    result_ours['solution_lengths'] = [len(e) for e in result_ours['solutions'] if e]
    try:
        result_ours['solution_lengths_count'] = {
            i: result_ours["solution_lengths"].count(i)
            for i in range(min(result_ours["solution_lengths"]), max(result_ours["solution_lengths"])+1)
        }
        
        result_ours['num_solutions_found'] = len(result_ours['times'])
        print(f"Successfully solved {len(result_ours['times'])} cases out of {len(result_ours['solutions'])}")
    except:
        print("Empty.")
    
    #print(name_of_model, result_ours)
    filename = f"testresults/kdistpre/{name_of_model}.json"
    with open(filename, "w") as f:
        json.dump(result_ours, f)
    
"""
        # Visualize result
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    ax = ax.ravel()
    ax[0].set_ylabel("Frequency")
    ax[1].set_xlabel("Number of nodes")

    key_to_text = {
        "solution_lengths":    "Solution lengths",
        'num_nodes_generated': "Number of nodes",
        "times":               "Time (s)",
    }

    for i, k in enumerate(["solution_lengths", "num_nodes_generated", "times"]):
        v = result_ours[k]
        if k=="solution_lengths":
            v_count = result_ours['solution_lengths_count']
            ax[i].bar(v_count.keys(), v_count.values(), width=1.0)
        else:
            ax[i].hist(v)
        ax[i].axvline(np.mean(v), color="#00ffff", label=f"mean={np.mean(v):.3f}")
        ax[i].set_xlabel(key_to_text[k])
        ax[i].legend()

    for i, (key_x, key_y) in enumerate([("solution_lengths", "num_nodes_generated"), ("num_nodes_generated", "times"), ("times", "solution_lengths")]):
        i += 3
        x, y = [result_ours[k] for k in [key_x, key_y]]
        ax[i].set_xlabel(key_to_text[key_x])
        ax[i].set_ylabel(key_to_text[key_y])

        x_range = np.linspace(0, max(x), 100)
        coef = np.mean(np.squeeze(np.array(y) / np.array(x)))
        ax[i].plot(x_range, x_range * coef, label=f"slope={coef:.6f}", color="#00ffff")
        ax[i].scatter(x, y)
        ax[i].legend()

    plt.show()
"""


if __name__=="__main__":
    #kvalueslist = [3000,5000]
    #Nur für den einen test mit trainingsteps gedacht
    #kvalueslist = [6]
    #for kval in kvalueslist:
    
    selsearchgoal = "default"
    #modellist = ["default","cross","onel","oll","pll"]
    #modellist = ["oll","pll"]
    modellist = ["default"]
    for selmodeltype in modellist:
        for runnumber in range(1,2):
            #Muss nochmal checken weil ich damals nichts kommentiert habe, aber glaube trainconfig legt fest worauf der cube bei reset zurückgesetzt wird
            #Bei oll wird der cube auf random oll state zurückgesetzt. Wenn random scramble applied wird ist das basically egal, wenn man random scramble
            #auskommentiert, kann man damit testen wie gut es von subgaol zu subgoal kommt weil man dann einfach von iwie cross zu oll testen kann.
            trainconfig = TrainConfig("default")
            searchconfig = SearchConfig(trainconfig,"default")

            env = Cube3(trainconfig,searchconfig)
            
        
            """"
            kdistance:
            model_name = f"default_k{kval}_3000steps_run{runnumber}"
            model_path = f"models/{model_name}.pth"
            
            set 500 test cases
            set correct patht to save results
            """
            #model_name = f"default_k{kval}_5000steps_run{runnumber}"
            #model_name = f"default_k6_{kval}steps_run{runnumber}"
            #model_path = f"models/{model_name}.pth"

            #model_path = f"models/{trainconfig.selectedgoal}_k{trainconfig.kdistance}_{trainconfig.num_steps}steps_run{runnumber}.pth"
            #model_path = "models/cross_k0_10000steps_run5.pth"
            
            model_name = f"{selmodeltype}_k0_5000steps_run{runnumber}"
            #model_name = f"default_k{_5000steps_run{runnumber}"
            #Nur für den einen test mit trainingsteps gedacht
            #model_name = f"default_k10_{kval}steps_run{runnumber}"
            model_path = f"models/{model_name}.pth"
            # Load a trained model from the specified path
            
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model file not found at `{model_path}`")

            loadmodel = Model()  

            state_dict = torch.load(model_path, map_location=device)

            loadmodel.load_state_dict(state_dict)

            loadmodel.to(device)
            loadmodel.eval() # Set the model to evaluation mode (no training)
            

            #Uncomment for cfop
            #model_name = f"searching_{selsearchgoal}_using_{model_name}"
            print("Now running:", model_path)
            
            #main(env, searchconfig, loadmodel,model_name)
            #print(f"Goal:\n{env.state.reshape(6,9)}")
            #env.apply_scramble("R R F U' B F D L D R'")
            #print(f"Scrambled:\n{env.state.reshape(6,9)}")

            

            use_fp16 = getattr(searchconfig, "ENABLE_FP16", False)

            # Step 1: Set up test state
            # --------------------------

            # Option A: solved cube
            env.reset()
            movelist = "D U F L L U' B F D L L U R' F' D R' F' U L D'"
            env.apply_scramble(movelist)
            test_state = np.copy(env.state)

            # Option B: scrambled cube
            # env.scramble()
            # test_state = np.copy(env.state)

            # Step 2: Format as model input
            # ------------------------------
            input_tensor = np.expand_dims(test_state, axis=0)  # shape: [1, state_dim]
            input_tensor = torch.from_numpy(input_tensor).to(device)

            # Step 3: Predict with model
            # ---------------------------
            loadmodel.eval()
            with torch.no_grad():
                with torch.cuda.amp.autocast(dtype=torch.float16) if use_fp16 else nullcontext():
                    logits = loadmodel(input_tensor)
                    probs = torch.nn.functional.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

            # Step 4: Display results
            # ------------------------
            print("\nPredicted Move Probabilities:")
            for ix, prob in zip(env.moves_ix_inference, probs):
                move_str = str(env.moves[ix])
                print(f"{move_str:4s} : {prob:.4f}")













