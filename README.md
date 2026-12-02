<div align="center">

# 🔥 Physics-Informed Neural Networks — Thermal Diffusivity Identification

**Recovering the hidden diffusivity α of the 1D heat equation from 50 noisy sensors, with a neural network that obeys the PDE.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Live%20demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://pinnapp-ejaww7epqfoihlxy8epe7u.streamlit.app)
[![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-F37626?logo=jupyter&logoColor=white)](pinn_diffusivite_thermique.ipynb)
[![Report](https://img.shields.io/badge/Report-PDF%2C%2036%20pages-1F3864)](report/rapport_pinn_diffusivite_thermique.pdf)

<img src="assets/final_summary.png" width="95%" alt="Exact solution, PINN solution and absolute error maps"/>

</div>

---

## ✨ Highlights

| | |
|---|---|
| 🎯 **Inverse problem solved** | α identified at **0.40601** for a true value of **0.4** → **1.5 % relative error** |
| 📉 **Forward problem** | Global L2 error ≈ **4.5 × 10⁻²** against the analytical solution |
| 🧪 **Noisy, sparse data** | Only **50 sensors** with Gaussian noise σ = 0.02 in the (x, t) domain |
| 🛡️ **Robustness study** | Error vs. noise level and vs. number of sensors, compared with the theoretical O(1/√N) rate |
| 🌐 **Interactive app** | Streamlit app: tune the parameters, train live and watch α converge |

## 🧠 The problem

$$\frac{\partial T}{\partial t} = \alpha \, \frac{\partial^2 T}{\partial x^2}, \qquad x \in [0,1],\; t \in [0,1]$$

Given scattered, noisy temperature measurements, find both the temperature field **T(x, t)** and the unknown coefficient **α**, without solving the direct problem iteratively.
A PINN does this by putting α in the network as a trainable parameter and penalising, in one loss:

- the **PDE residual** at collocation points (computed with automatic differentiation),
- the **initial and boundary conditions**,
- the **mismatch with the sensor data**.

## 🗺️ What the notebook covers

1. **Analytical solution**: ground truth and sensitivity of T to α
2. **Finite-difference baseline**: explicit scheme, checked against the exact solution
3. **PINN architecture**: fully connected tanh network, Adam → L-BFGS optimisation
4. **Training data**: 50 noisy sensors + collocation, initial and boundary points
5. **Forward problem**: α known, learn T(x, t)
6. **Inverse problem**: α learned jointly with T(x, t)
7. **Robustness analysis**: noise level and sensor count
8. **Results summary**

<table>
<tr>
<td><img src="assets/pinn_inverse.png" alt="Inverse PINN: loss, loss terms, alpha convergence and error map"/></td>
<td><img src="assets/robustness.png" alt="Robustness to noise and to the number of sensors"/></td>
</tr>
<tr>
<td align="center"><sub>Inverse problem: loss terms and convergence of α toward 0.4</sub></td>
<td align="center"><sub>Robustness to noise and to the number of sensors</sub></td>
</tr>
</table>

## 🚀 Run it

```bash
pip install torch numpy matplotlib scipy
jupyter notebook pinn_diffusivite_thermique.ipynb
```

Or open the **[live Streamlit app](https://pinnapp-ejaww7epqfoihlxy8epe7u.streamlit.app)**.

## 📁 Repository

```
├── pinn_diffusivite_thermique.ipynb   # full code, reproduces every result step by step
├── report/
│   └── rapport_pinn_diffusivite_thermique.pdf   # 36-page report: theory, implementation, results
└── assets/                            # figures used in this README
```

## 👥 Authors

**Abderrahmane Larhouil** & **Issam Zahraoui**, École Mohammadia d'Ingénieurs, Modelling & Scientific Computing (2026).

> The notebook and report are written in French.
