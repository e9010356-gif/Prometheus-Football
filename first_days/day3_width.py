import pandas as pd


def team_shape(positions):
    if not positions:
        return None, None
    mean = sum(positions) / len(positions)
    spread = max(positions) - min(positions)
    return mean, spread


path = "data/raw/Sample_Game_1_RawTrackingData_Home_Team.csv"
df = pd.read_csv(path, skiprows=2)

# Rename columns: "Player11" -> "Player11_x", "Unnamed: 4" -> "Player11_y"
columns = df.columns.tolist()
rename_map = {}
for i in range(len(columns)):
    name = columns[i]
    if name.startswith("Player") or name == "Ball":
        rename_map[name] = name + "_x"
        rename_map[columns[i + 1]] = name + "_y"
df = df.rename(columns=rename_map)

# Collect player ids: "Player11_x" -> "Player11"
player_ids = []
for col in df.columns:
    if col.startswith("Player") and col.endswith("_x"):
        player_ids.append(col[:-2])

GOALKEEPER = "Player11"
first_row = df.iloc[0]

x_positions = []
y_positions = []
for pid in player_ids:
    if pid == GOALKEEPER:
        continue
    x = first_row[pid + "_x"]
    y = first_row[pid + "_y"]
    if pd.isna(x) or pd.isna(y):
        continue
    x_positions.append((x - 0.5) * 105)
    y_positions.append((0.5 - y) * 68)

print("Players found:", len(y_positions))
mean_y, width = team_shape(y_positions)
mean_x, length = team_shape(x_positions)
print("Width (m):", round(width, 2))
print("Length (m):", round(length, 2))
