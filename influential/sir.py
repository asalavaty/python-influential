#! usr/bin/env python3

# Import the requirements
import igraph
from random import random, randint

# =============================================================================
#
#    Simulate SIR
#
# =============================================================================

def simulate_sir(graph, beta, gamma, no_sim = 100):

    """
    
    This function runs simulations for an SIR (susceptible-infected-recovered) model, on a graph. 
    The SIR model is a simple model from epidemiology that simulates the spread of disease in a comunity. 
    The individuals of the population might be in three states: susceptible, infected and recovered. 
    Recovered people are assumed to be immune to the disease. 
    Susceptibles become infected with a rate that depends on their number of infected neighbors. 
    Infected people become recovered with a constant rate. 
    The number of timesteps for performing each simulation is randomly selected from the 
    range of numbers between 1 and half of the number of network nodes (1/2*graph.vcount()).
    In this function, the initially infected individual is randomly selected from 
    all network vertices in each simulation round.

    graph: The graph to be evaluated.
    :type graph: A graph (network) of the igraph class (igraph.Graph).

    beta: The rate of infection of an individual that is susceptible and has a single infected neighbor (should be a positive scalar/float between 0 and 1). 
    The infection rate of a susceptible individual with n infected neighbors is n times beta. Formally this is the rate parameter of an exponential distribution.
    :type beta: float

    gamma: The rate of recovery of an infected individual (should be a positive scalar/float between 0 and 1). 
    Formally this is the rate parameter of an exponential distribution.
    :type gamma: float

    no_sim: The number simulation runs to perform.
    :type no_sim: int

    :return: A list of discotionaries with a length equal to the number of simulations (no_sim). Each dictionary 
    consists of three keys including Susceptible, Infected, and Recovered, and each key has values corresponding to 
    the timesteps of the respective simulation round.

    """

    # Get the number of vertices in the graph
    N = graph.vcount()

    # Neighbour lists are retrieved once (the order of the igraph neighbours is preserved)
    neighbor_list = [graph.neighbors(v) for v in range(N)]

    final_result = []

    for i in range(no_sim):

        # Define times based on N
        times = randint(1, round(N/2))

        # Initialize the vertex states: all vertices are susceptible initially (0),
        # and one random vertex is infected (1); recovered vertices are coded as 2
        status = [0] * N
        status[randint(0, N - 1)] = 1

        # Initialize the number of susceptible, infected, and recovered vertices
        S = [N - 1]
        I = [1]
        R = [0]

        # Run the simulation for times timesteps
        for t in range(times):
            # Get the number of infected and recovered vertices
            num_infected = status.count(1)
            num_recovered = status.count(2)

            S.append(N - (num_infected + num_recovered))
            I.append(num_infected)
            R.append(num_recovered)

            # For each infected vertex, try to infect its neighbors
            for v in [x for x in range(N) if status[x] == 1]:
                for neighbor in neighbor_list[v]:
                    if status[neighbor] == 0 and random() < beta:
                        status[neighbor] = 1

            # For each infected vertex, try to recover
            for v in [x for x in range(N) if status[x] == 1]:
                if random() < gamma:
                    status[v] = 2
                    R[-1] += 1

        final_result.append(dict(Susceptible = S, Infected = I, Recovered = R))

    return final_result
