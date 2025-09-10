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

import matplotlib.pyplot as plt
from cycler import cycler; plt.rcParams["axes.prop_cycle"] = cycler(color=["#000000", "#2180FE", "#EB4275"])
from IPython.display import clear_output

import torch
from torch import nn
os.chdir(os.path.dirname(os.path.abspath(__file__)))
print(torch.__version__)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(torch.cuda.is_available())

print(f'device: {device}')
print(f'os.cpu_count(): {os.cpu_count()}')





print(os.getcwd())



class TrainConfig:
    def __init__(self, selgoal="default", kdist=0):
        # Training hyperparameters
        self.max_depth = 26
        self.batch_size_per_depth = 1000
        #self.num_steps = 4000
        self.num_steps = 5000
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
    def __init__(self, train_config=None):
        self.beam_width = 2**10
        self.ENABLE_FP16 = True
        #As far as I can tell this only matters for the actual search, so during training this can be set to whatever
        self.searchgoal = "pll"
        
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



'''
class Cube3:
    """
    A class for 3x3x3 Rubik's Cube
    """
    def __init__(self):
        self.DTYPE = np.int64
        self.kdist = trainconfig.kdistance
        self.defaultcube = False
        self.selgoal = trainconfig.selectedgoal
        self.customstate = None
        if trainconfig.customstate is not None:
            self.customstate = np.copy(trainconfig.customstate)
            
       
        


        # Define moves
        ## faces and turns
        faces = ["U", "D", "L", "R", "B", "F"]
        ## [90 degrees clockwise, 90 degrees counter-clockwise]
        degrees = ["", "'"]
        degrees_inference = degrees[::-1]
        self.moves = [f"{f}{n}" for f in faces for n in degrees]
        self.moves_inference = [f"{f}{n}" for f in faces for n in degrees_inference]

        # Opposite faces
        self.pairing = {
            "R": "L",
            "L": "R",
            "F": "B",
            "B": "F",
            "U": "D",
            "D": "U",
        }
        # Prohibit obviously redundant moves.
        self.moves_available_after = {
            m: [v for v in self.moves if v[0] != m[0]] + [m]
            for m in self.moves
        } # self-cancelling moves on the same face

        # [OPTIMIZATION] slicing by move string (e.g., R', U, F) => indices (e.g., 2, 6, 1)
        self.moves_ix = [self.moves.index(m) for m in self.moves]
        self.moves_ix_available_after = {
            self.moves.index(m): [self.moves.index(m) for m in available_moves]
            for m, available_moves in self.moves_available_after.items()
        }
        self.moves_ix_inference = [self.moves.index(m) for m in self.moves_inference]
        self.pairing_ix = {
            0: 1,
            1: 0,
            2: 3,
            3: 2,
            4: 5,
            5: 4,
        } # Points to the opposite face index

        # Vectorize the sticker group replacement operations
        self.__vectorize_moves()
        
        # Define initial and goal state
        self.goal = np.arange(0, 9 * 6, dtype=self.DTYPE) // 9
        self.reset()
        

    def reset(self):
        """Resets the cube to the starting state. (In the original starting=goal=completely solved, here it is modified)"""
        
        #This function is also used in the solving phase. There, a scramble is applied to a default cube to generate the test state. For this, we need to generate a completely default cube   
        #Thats why I bypass all of the custom stuff if defaultcube is true
        self.state = np.arange(0, 9 * 6, dtype=self.DTYPE) // 9        

        if self.defaultcube:
            
            self.goal = np.copy(self.state)
        
        else:
            
            #Cubes get set to a starting state based on the TrainSettings.selectedgoal settings
            if self.selgoal == "default":
                
                #"""Resets the cube state to the solved state."""
                #self.state = np.arange(0, 9 * 6, dtype=self.DTYPE) // 9
                
                """Resets the cube state to a state that is k moves away from the solved state (k>=0)"""
                self.state = np.arange(0, 9 * 6, dtype=self.DTYPE) // 9
                
            
                # Ist nur halb richtig, weil sich Züge canceln könnten. Kann implementation aus scramble rippen.
                for i in range(self.kdist):
                    # Wähle einen zufälligen Zug aus
                    randmove = random.choice(self.moves_ix)  # Bezieht sich auf indexierte Bewegungen
                    # Wende den Zug auf den Cube an
                    self.finger_ix(randmove)
                    #print(randmove)
                        
                
        


            elif self.selgoal == "customstate":
                self.state = np.copy(self.customstate)
              
                # Ist nur halb richtig, weil sich Züge canceln könnten. Kann implementation aus scramble rippen.
                for i in range(self.kdist):
                    # Wähle einen zufälligen Zug aus
                    randmove = random.choice(self.moves_ix)  # Bezieht sich auf indexierte Bewegungen
                    # Wende den Zug auf den Cube an
                    self.finger_ix(randmove)
                    #print(randmove)
                    
            
            
            elif (self.selgoal == "pll" or self.selgoal == "oll" 
                or self.selgoal == "onel" or self.selgoal == "cross"):
                
                customscramble = random.choice(trainconfig.customstartingscrambles)
                #print(pllscramble)
                #print(self.state)
                self.apply_scramble(customscramble)
                #print(self.state)
                # Ist nur halb richtig, weil sich Züge canceln könnten. Kann implementation aus scramble rippen.
                for i in range(self.kdist):
                    # Wähle einen zufälligen Zug aus
                    randmove = random.choice(self.moves_ix)  # Bezieht sich auf indexierte Bewegungen
                    # Wende den Zug auf den Cube an
                    self.finger_ix(randmove)
                    #print(randmove)
        
                    
            self.goal = np.copy(self.state)


    def is_solved(self):
        """Checks if the cube is in the solved state."""
        if SearchConfig.searchgoal == "default":
            
            return np.all(self.state == self.goal)
        
        elif SearchConfig.searchgoal == "pll":
            #Top and bottom are completely solved + 2 bottom layers on the sides
            topsolved = np.all(self.state[0:9] == 0)
            bottomsolved = np.all(self.state[9:18] == 1)
            l_twolayerssolved =  np.all(self.state[[18, 19, 21, 22, 24, 25]] == 2)
            r_twolayerssolved =  np.all(self.state[[27, 28, 30, 31, 33, 34]] == 3)
            b_twolayersolved =  np.all(self.state[[36, 37, 39, 40, 42, 43]] == 4)
            f_twolayersolved =  np.all(self.state[[45, 46, 48, 49, 51, 52]] == 5)
        
            return topsolved and bottomsolved and l_twolayerssolved and r_twolayerssolved and b_twolayersolved and f_twolayersolved
        
        elif SearchConfig.searchgoal == "oll":
            #Bottom layer is solved + 2 bottom layers on the sides
            bottomsolved = np.all(self.state[9:18] == 1)
            l_twolayerssolved =  np.all(self.state[[18, 19, 21, 22, 24, 25]] == 2)
            r_twolayerssolved =  np.all(self.state[[27, 28, 30, 31, 33, 34]] == 3)
            b_twolayersolved =  np.all(self.state[[36, 37, 39, 40, 42, 43]] == 4)
            f_twolayersolved =  np.all(self.state[[45, 46, 48, 49, 51, 52]] == 5)
        
            return bottomsolved and l_twolayerssolved and r_twolayerssolved and b_twolayersolved and f_twolayersolved
        
        elif SearchConfig.searchgoal == "onel":
            #Bottom layer is solved + 2 bottom layers on the sides
            bottomsolved = np.all(self.state[9:18] == 1)
            l_firstlayerssolved =  np.all(self.state[[18, 21, 24]] == 2)
            r_firstlayerssolved =  np.all(self.state[[27, 30, 33]] == 3)
            b_firstlayersolved =  np.all(self.state[[36, 39, 42]] == 4)
            f_firstlayersolved =  np.all(self.state[[45, 48, 51]] == 5)
        
            return bottomsolved and l_firstlayerssolved and r_firstlayerssolved and b_firstlayersolved and f_firstlayersolved
        
        elif SearchConfig.searchgoal == "cross":
            #Bottom layer is solved + 2 bottom layers on the sides
            bottomsolved = np.all(self.state[[10, 12, 13, 14, 16]] == 1)
            l_firstlayerssolved =  np.all(self.state[[21, 22]] == 2)
            r_firstlayerssolved =  np.all(self.state[[30, 31]] == 3)
            b_firstlayersolved =  np.all(self.state[[39, 40]] == 4)
            f_firstlayersolved =  np.all(self.state[[48, 49]] == 5)
           
            return bottomsolved and l_firstlayerssolved and r_firstlayerssolved and b_firstlayersolved and f_firstlayersolved


    def finger(self, move):
        """Applies a single move on the cube state using move string."""
        self.state[self.sticker_target[move]] = self.state[self.sticker_source[move]]

    def finger_ix(self, ix):
        """The same `finger` method **but using indices of moves for faster execution"""
        self.state[self.sticker_target_ix[ix]] = self.state[self.sticker_source_ix[ix]]

    def apply_scramble(self, scramble):
        """Applies a sequence of moves (scramble) to the cube state."""
        if isinstance(scramble, str):
            scramble = scramble.split()
        for m in scramble:
            if m[-1]=='2':
                for _ in range(2):
                    self.finger(m[0])
            else:
                    self.finger(m)
    
    def set_defaultcube(self, isDefault):
        self.defaultcube = isDefault
        
    def scrambler(self, scramble_length):
        """
        Generates a random scramble of given length and returns the cube state and scramble moves as a generator.
        Please note that index-based implementations (faster) follow commented lexical logics.
        """
        while True:
            # Reset the cube state, scramble, and return cube state and scramble moves
            self.reset()
            scramble = []
            
            #print("NEW CUBE:", self.state, "GOAL:", self.goal)

            for i in range(scramble_length):
                if i:
                    last_move = scramble[-1]
                    if i > 1:   # [3rd~ moves]
                        while True:
                            # move = random.choice(self.moves_available_after[last_move])
                            move = random.choice(self.moves_ix_available_after[last_move])

                            if scramble[-2] == last_move == move:
                                # Three subsequent moves on the same face, which could be one
                                continue
                            # elif (
                            #     scramble[-2][0] == move[0] and len(scramble[-2] + move) == 3
                            #     and last_move[0] == self.pairing[move[0]]
                            # ):
                            elif (
                                scramble[-2]//2 == move//2 and scramble[-2]%2 != move%2
                                and last_move//2 == self.pairing_ix[move//2]
                            ):
                                # Two mutually canceling moves sandwiching an opposite face move
                                continue
                            else:
                                break
                    else:       # [2nd move]
                        # move = random.choice(self.moves_available_after[last_move])
                        move = random.choice(self.moves_ix_available_after[last_move])
                else:           # [1st move]
                    # move = random.choice(self.moves)
                    move = random.choice(self.moves_ix)

                # self.finger(move)
                self.finger_ix(move)
                scramble.append(move)

                yield self.state, move


    def __vectorize_moves(self):
        """
        Vectorizes the sticker group replacement operations for faster computation.
        This method defines ```self.sticker_target``` and ```self.sticker_source``` to manage sticker colors (target is replaced by source).
        They define indices of target and source stickers so that the moves can be vectorized.

        Colors:

                0 0 0
                0 0 0
                0 0 0
        2 2 2   5 5 5   3 3 3   4 4 4
        2 2 2   5 5 5   3 3 3   4 4 4
        2 2 2   5 5 5   3 3 3   4 4 4
                1 1 1
                1 1 1
                1 1 1

        Order of stickers on each face:

             2   5   8
             1   4   7
            [0]  3   6

        Indices of state (each starting with 9*(n-1)):

                         2   5   8
                         1   4   7
                        [0]  3   6
             20  23 26  47  50  53  29  32 35  38  41 44
             19  22 25  46  49  52  28  31 34  37  40 43
            [18] 21 24 [45] 48  51 [27] 30 33 [36] 39 42
                        11   14 17
                        10   13 16
                        [9]  12 15
        """
        self.sticker_target, self.sticker_source = dict(), dict()

        self.sticker_replacement = {
            # Sticker A is replaced by another sticker at index B -> A:B
            'U':{0: 6, 1: 3, 2: 0, 3: 7, 5: 1, 6: 8, 7: 5, 8: 2, 20: 47, 23: 50, 26: 53, 29: 38, 32: 41, 35: 44, 38: 20, 41: 23, 44: 26, 47: 29, 50: 32, 53: 35},
            'D':{9: 15, 10: 12, 11: 9, 12: 16, 14: 10, 15: 17, 16: 14, 17: 11, 18: 36, 21: 39, 24: 42, 27: 45, 30: 48, 33: 51, 36: 27, 39: 30, 42: 33, 45: 18, 48: 21, 51: 24},
            'L':{0: 44, 1: 43, 2: 42, 9: 45, 10: 46, 11: 47, 18: 24, 19: 21, 20: 18, 21: 25, 23: 19, 24: 26, 25: 23, 26: 20, 42: 11, 43: 10, 44: 9, 45: 0, 46: 1, 47: 2},
            'R':{6: 51, 7: 52, 8: 53, 15: 38, 16: 37, 17: 36, 27: 33, 28: 30, 29: 27, 30: 34, 32: 28, 33: 35, 34: 32, 35: 29, 36: 8, 37: 7, 38: 6, 51: 15, 52: 16, 53: 17},
            'B':{2: 35, 5: 34, 8: 33, 9: 20, 12: 19, 15: 18, 18: 2, 19: 5, 20: 8, 33: 9, 34: 12, 35: 15, 36: 42, 37: 39, 38: 36, 39: 43, 41: 37, 42: 44, 43: 41, 44: 38},
            'F':{0: 24, 3: 25, 6: 26, 11: 27, 14: 28, 17: 29, 24: 17, 25: 14, 26: 11, 27: 6, 28: 3, 29: 0, 45: 51, 46: 48, 47: 45, 48: 52, 50: 46, 51: 53, 52: 50, 53: 47}
        }
        for m in self.moves:
            if len(m) == 1:
                assert m in self.sticker_replacement
            else:
                if "'" in m:
                    self.sticker_replacement[m] = {
                        v: k for k, v in self.sticker_replacement[m[0]].items()
                    }
                elif "2" in m:
                    self.sticker_replacement[m] = {
                        k: self.sticker_replacement[m[0]][v]
                        for k, v in self.sticker_replacement[m[0]].items()
                    }
                else:
                    raise

            self.sticker_target[m] = list(self.sticker_replacement[m].keys())
            self.sticker_source[m] = list(self.sticker_replacement[m].values())

            for i, idx in enumerate(self.sticker_target[m]):
                assert self.sticker_replacement[m][idx] == self.sticker_source[m][i]

        # For index slicing
        self.sticker_target_ix = np.array([np.array(self.sticker_target[m]) for m in self.moves])
        self.sticker_source_ix = np.array([np.array(self.sticker_source[m]) for m in self.moves])

'''

env = Cube3(trainconfig,searchconfig)
print(len(env.moves))
#print(env.customstate)
#print(env.state)
#print(env.goal)
#print(env.is_solved())
#env.finger("B")
#print(env.state)
#print(env.is_solved())









'''



class LinearBlock(nn.Module):
    """
    Linear layer with ReLU and BatchNorm
    """
    def __init__(self, input_prev, embed_dim):
        super(LinearBlock, self).__init__()
        self.fc = nn.Linear(input_prev, embed_dim)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm1d(embed_dim)

    def forward(self, inputs):
        x = inputs
        x = self.fc(x)
        x = self.relu(x)
        x = self.bn(x)
        return x

class ResidualBlock(nn.Module):
    """
    Residual block with two linear layers
    """
    def __init__(self, embed_dim):
        super(ResidualBlock, self).__init__()
        self.layers = nn.ModuleList([
            LinearBlock(embed_dim, embed_dim),
            LinearBlock(embed_dim, embed_dim)
        ])

    def forward(self, inputs):
        x = inputs
        for layer in self.layers:
            x = layer(x)
        x += inputs # skip-connection
        return x


class Model(nn.Module):
    """
    Fixed architecture following DeepCubeA.
    """
    def __init__(self, input_dim=324, output_dim=len(env.moves)):
        super(Model, self).__init__()
        self.input_dim = input_dim
        self.embedding = LinearBlock(input_dim, 5000)
        self.layers = nn.ModuleList([
            LinearBlock(5000,1000),
            ResidualBlock(1000),
            ResidualBlock(1000),
            ResidualBlock(1000),
            ResidualBlock(1000)
        ])
        self.output = nn.Linear(1000, output_dim)

    def forward(self, inputs):
        # int indices => float one-hot vectors
        x = nn.functional.one_hot(inputs, num_classes=6).to(torch.float)
        x = x.reshape(-1, self.input_dim)
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        logits = self.output(x)
        return logits
'''
#model = Model()
#model.to(device)





class ScrambleGenerator(torch.utils.data.Dataset):
    def __init__(
            self,
            num_workers=os.cpu_count(),
            max_depth=trainconfig.max_depth,
            total_samples=trainconfig.num_steps*trainconfig.batch_size_per_depth
        ):
        self.num_workers = num_workers
        self.max_depth = max_depth
        self.envs = [Cube3(trainconfig,searchconfig) for _ in range(num_workers)]
        #print(len(self.envs))
        #print(self.envs[0].state)
        self.generators = [env.scrambler(self.max_depth) for env in self.envs]

        self.total_samples = total_samples

    def __len__(self):
        return self.total_samples

    def __getitem__(self, i):
        ''' generate one scramble, consisting of `self.max_depth` data points '''
        worker_idx = i % self.num_workers
        X = np.zeros((self.max_depth, 54), dtype=int)
        y = np.zeros((self.max_depth,), dtype=int)
        for j in range(self.max_depth):
            state, last_move = next(self.generators[worker_idx])
            #print(state)
            #print(last_move)
            X[j, :] = state
            y[j] = last_move
        return X, y

def plot_loss_curve(h, save_path):
    fig, ax = plt.subplots(1, 1)
    ax.plot(h)
    ax.set_xlabel("Steps")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_xscale("log")
    
    fig.savefig(save_path)
    plt.close(fig)


def train(model, dataloader, runnumber = 0):
    print(trainconfig.selectedgoal)
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=trainconfig.learning_rate)
    g = iter(dataloader)
    h = []
    ctx = torch.cuda.amp.autocast(dtype=torch.float16) if trainconfig.ENABLE_FP16 else nullcontext()

    for i in trange(1, trainconfig.num_steps + 1):
        batch_x, batch_y = next(g)
        batch_x, batch_y = batch_x.reshape(-1, 54).to(device), batch_y.reshape(-1).to(device)

        with ctx:
            pred_y = model(batch_x)
            loss = loss_fn(pred_y, batch_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        

        h.append(loss.item())
        #if trainconfig.INTERVAL_PLOT and i % trainconfig.INTERVAL_PLOT == 0:
            #clear_output()
            #plot_loss_curve(h)
        if trainconfig.INTERVAL_SAVE and i % trainconfig.INTERVAL_SAVE == 0:
            torch.save(model.state_dict(), f"models/{trainconfig.selectedgoal}_k{trainconfig.kdistance}_{i}steps_run{runnumber}.pth")
            print("Model saved.")
    print(f"Trained on data equivalent to {trainconfig.batch_size_per_depth * trainconfig.num_steps} solves.")
    print(loss.item())
    with open("plots/lossvalues.txt", "a") as f:
        f.write(f"{trainconfig.selectedgoal}_k{trainconfig.kdistance}_{trainconfig.num_steps}steps_run{runnumber} Final loss: {loss.item():.6f}\n\n")    


    plot_loss_curve(h, f"plots/{trainconfig.selectedgoal}_k{trainconfig.kdistance}_{trainconfig.num_steps}loss_run{runnumber}.png")
    torch.save(model.state_dict(), f"models/{trainconfig.selectedgoal}_k{trainconfig.kdistance}_{trainconfig.num_steps}steps_run{runnumber}.pth")
    print(f"saved {trainconfig.selectedgoal}_k{trainconfig.kdistance}_{trainconfig.num_steps}steps_run{runnumber}.pth")
    return model


modelist = ["cross","onel","oll","pll"]
for i in range(6,7,2):
    
 
    for j in range(5,6):
      
        #erst configs anpassen
        trainconfig = TrainConfig("default",i)
        searchconfig = SearchConfig(trainconfig)

        #dann cube erstellen
        env = Cube3(trainconfig,searchconfig)
        #dann model erstellen
        model = Model()
        model.to(device)    





        #Data loader


        dataloader = torch.utils.data.DataLoader(
            ScrambleGenerator(),
            num_workers=0,
            #Das ist wie viele 
            batch_size=trainconfig.batch_size_per_depth
        )

        model = train(model, dataloader, j)
        
