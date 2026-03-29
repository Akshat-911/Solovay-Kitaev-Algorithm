import json
import matplotlib.pyplot as plt

# Load data
with open("results.json", "r") as f:
    data = json.load(f)

# Extract values
depth = [d["depth"] for d in data]
distance = [d["distance"] for d in data]
fidelity = [d["fidelity"] for d in data]
gates = [d["gates"] for d in data]

# =========================================================
# 1. Distance vs Depth (hardware error)
# =========================================================
plt.figure()
plt.plot(depth, distance, marker='o')
plt.xlabel("Depth")
plt.ylabel("Hardware Distance")
plt.title("Hardware Error vs Depth")
plt.grid()
plt.savefig("hw_distance.png")

# =========================================================
# 2. Fidelity vs Depth (ideal)
# =========================================================
plt.figure()
plt.plot(depth, fidelity, marker='o')
plt.xlabel("Depth")
plt.ylabel("Fidelity")
plt.title("Fidelity vs Depth")
plt.grid()
plt.savefig("hw_fidelity.png")

# # =========================================================
# # 3. Gate count vs Depth
# # =========================================================
# plt.figure()
# plt.plot(depth, gates, marker='o')
# plt.xlabel("Depth")
# plt.ylabel("Number of Gates")
# plt.title("Gate Growth vs Depth (SK Explosion)")
# plt.grid()
# plt.savefig("hw_gates.png")

# =========================================================
# 4. Combined (MOST IMPORTANT)
# =========================================================
plt.figure()
plt.plot(depth, fidelity, marker='o', label="Fidelity (Ideal)")
plt.plot(depth, distance, marker='o', label="Hardware Error")
plt.xlabel("Depth")
plt.ylabel("Value")
plt.title("Theory vs Hardware Performance")
plt.legend()
plt.grid()
plt.savefig("hw_combined.png")

# =========================================================
# 5. Tradeoff curve (KEY INSIGHT)
# =========================================================
plt.figure()
plt.plot(fidelity, distance, marker='o')
plt.xlabel("Fidelity")
plt.ylabel("Hardware Error")
plt.title("Fidelity vs Hardware Error Tradeoff")
plt.grid()
plt.savefig("hw_tradeoff.png")

print("✅ All hardware plots generated!")