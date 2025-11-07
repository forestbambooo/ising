import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# ---- イジングモデルの基本関数 ----
def init_lattice(n):
    # ランダムに±1を配置
    return np.random.choice([-1, 1], size=(n, n))

def energy_change(lattice, i, j, J=1.0):
    n = lattice.shape[0]
    s = lattice[i, j]
    # 最近接相互作用（周期境界）
    nb = (
        lattice[(i - 1) % n, j]
        + lattice[(i + 1) % n, j]
        + lattice[i, (j - 1) % n]
        + lattice[i, (j + 1) % n]
    )
    dE = 2 * J * s * nb
    return dE

def metropolis_step(lattice, beta, n_steps=1):
    n = lattice.shape[0]
    for _ in range(n_steps * n * n):
        i = np.random.randint(0, n)
        j = np.random.randint(0, n)
        dE = energy_change(lattice, i, j)
        if dE <= 0:
            lattice[i, j] *= -1
        else:
            if np.random.rand() < np.exp(-beta * dE):
                lattice[i, j] *= -1
    return lattice

# ---- Streamlit アプリ本体 ----
st.title("2D Ising Model Viewer 🧊🟥")

# サイドバーでパラメータを設定
st.sidebar.header("Parameters")
size = st.sidebar.slider("Lattice size (N×N)", 10, 200, 40, 10)
temperature = st.sidebar.slider("Temperature T", 0.5, 5.0, 2.5, 0.1)
n_sweeps = st.sidebar.slider("MC sweeps per update", 1, 50, 5)
beta = 1.0 / temperature

# セッションに格子を保存しておく
if "lattice" not in st.session_state or st.session_state["lattice"].shape[0] != size:
    st.session_state["lattice"] = init_lattice(size)

col1, col2 = st.columns(2)
with col1:
    if st.button("Random initialize"):
        st.session_state["lattice"] = init_lattice(size)

with col2:
    if st.button("MC update"):
        st.session_state["lattice"] = metropolis_step(
            st.session_state["lattice"], beta, n_steps=n_sweeps
        )

# 描画
fig, ax = plt.subplots()
# スピンが+1を赤、-1を青っぽく
ax.imshow(st.session_state["lattice"], cmap="bwr", vmin=-1, vmax=1)
ax.set_xticks([])
ax.set_yticks([])
ax.set_title(f"T = {temperature:.2f}, size = {size}")

st.pyplot(fig)

st.markdown(
    """
    - **Random initialize**: 格子をランダムにリセットします  
    - **MC update**: Metropolis法で指定回数スイープして、平衡に近づけます  
    - 温度を下げるとドメインが大きくなって“秩序化”してくるのが見えます
    """
)
