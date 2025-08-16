import random

# Parameters
alpha = 0.1
gamma = 0.9
epsilon = 0.2
episodes = 50000

# Q-table
Q = {}

# Initialize board
def new_board():
    return [' ' for _ in range(9)]

# Possible actions
def available_moves(board):
    return [i for i, v in enumerate(board) if v == ' ']

# Check winner
def check_winner(board):
    win_states = [
        [0,1,2], [3,4,5], [6,7,8],
        [0,3,6], [1,4,7], [2,5,8],
        [0,4,8], [2,4,6]
    ]
    for state in win_states:
        if board[state[0]] == board[state[1]] == board[state[2]] != ' ':
            return board[state[0]]
    return None

# Q-learning action selection
def choose_action(state, moves):
    if random.uniform(0, 1) < epsilon:
        return random.choice(moves)  # explore
    else:
        qs = [Q.get((state, a), 0) for a in moves]
        max_q = max(qs)
        max_actions = [moves[i] for i, q in enumerate(qs) if q == max_q]
        return random.choice(max_actions)

# Play one episode
def play_game():
    board = new_board()
    state_history = []
    player = 'X'
    while True:
        state = ''.join(board)
        moves = available_moves(board)
        action = choose_action(state, moves)
        board[action] = player
        state_history.append((state, action))
        winner = check_winner(board)
        if winner or not available_moves(board):
            reward = 1 if winner == 'X' else -1 if winner == 'O' else 0.5
            for s, a in reversed(state_history):
                old_q = Q.get((s, a), 0)
                Q[(s, a)] = old_q + alpha * (reward - old_q)
                reward = -reward
            break
        player = 'O' if player == 'X' else 'X'

# Training
for _ in range(episodes):
    play_game()

print("Training complete! Q-table size:", len(Q))
