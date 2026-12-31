# Topo2fault

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21727936.svg)](https://doi.org/10.5281/zenodo.21727936)

## What is Topo2fault?

Topo2fault infers the geometry of a thrust fault at depth from the bedrock rivers that cross it, and predicts the earthquake-cycle velocities of that fault. It is the code of Noh and Meade, *Topographic Constraints on Fault Geometry and the Earthquake Cycle Kinematics at the Himalaya*.

Bedrock rivers erode at $E=KA^mS^n$ ([Whipple & Tucker, 1999](https://doi.org/10.1029/1999JB900120)), with $K$ the erodibility, $A$ the upstream drainage area and $S$ the channel slope. At topographic steady state erosion balances rock uplift $U$, so the channel steepness index $k_s=SA^{m/n}$ ([Wobus et al., 2006](https://doi.org/10.1130/2006.2398(04))) equals $(U/K)^{1/n}$. In fault-bend folding ([Suppe, 1983](https://doi.org/10.2475/ajs.283.7.684)), rock moving over a fault segment with dip $\theta$ at slip rate $\dot{s}$ rises at $U=\dot{s}\sin\theta$. Together,

```math
k_s(x)^n=\frac{U(x)}{K(x)}=\frac{\dot{s}\sin\theta(x)}{K(x)}.
```

A channel therefore steepens where the fault steepens or where the rock is less erodible, and a river profile alone cannot separate the two. Topo2fault assumes spatially uniform erodibility, so every change in channel steepness maps to a change in fault dip. Because $K$ and $\dot{s}$ are unknown, the profiles constrain only relative changes in dip, and one place of known dip pins the absolute dips: the frontal flat of the fault, north of the ramp at the Main Frontal Thrust (MFT), with dip $\theta_0$ and channel steepness $k_{s,0}$ above it,

```math
\frac{\sin\theta(x)}{\sin\theta_0}=\left(\frac{k_s(x)}{k_{s,0}}\right)^{n}.
```

An interactive version of the convergence partition (Text S3 of the paper) is available [here](https://braydennohprojects.github.io/CoInterFaultFold/Version5/partition_sim/).

## Inversion

The channel profile is linear in the steepness,

```math
z(s)=z_0+\int_0^{s}k_s\left(\frac{A}{\bar{A}}\right)^{-m/n}\mathrm{d}s',
```

so topo2fault solves for $k_s$ at nodes every 2.5 km along the MFT-normal section by linear least squares, with a Gaussian-process prior (Matérn 3/2, correlation length 10 km) on $k_s-k_{s,0}$. $k_{s,0}$ is the mean steepness of the downstream 15 km of the bedrock reach, taken to lie above the frontal flat. The dip follows from the equation above with $\theta_0=5^\circ$, $n=2/3$ and $m/n=0.5$, and integrating the dip from the MFT gives the fault depth. Outside the bedrock reach the prior carries the steepness back to that of the flat.

## Earthquake cycle

The uplift $U=\dot{s}\sin\theta$ above is the long-term, cycle-averaged field. Over a balanced cycle it splits as

```math
v_\mathrm{interseismic}=v_\mathrm{long\text{-}term}-v_\mathrm{coseismic},
```

so geometry recovered from topography also predicts the geodetic fields. At a fault bend, flexural slip folds the hanging wall across an axial surface; material crossing it changes velocity discontinuously, and that jump deforms the elastic half-space exactly as fault slip does, so each axial surface is carried as a dislocation ([Souter & Hager, 1997](https://doi.org/10.1029/97JB00209)) alongside the fault segments. The coseismic field is the coupling times the slip on the fault and on the axial surfaces. Coupling is 1 from the MFT to a transition zone across which it falls to 0 ([Wang et al., 2003](https://doi.org/10.1029/2001JB001227)); its position and width are searched on a grid, and at each node the slip rate (prior 18 ± 2.5 mm/yr) and an offset for each vertical dataset are solved by generalized least squares, fitted to horizontal and vertical rates together, with InSAR rates weighted by their spatially correlated noise. `earthquake_cycle.ipynb` derives the forward model from scratch.

## Code

This repository archives the inversion and the earthquake-cycle fits applied to 15 Himalayan rivers (Beas to Dudh Koshi).

```
run_table1.py            fault geometry of the 15 rivers, Table 1 of the paper (2 s) -> results/table1.csv
run_coupling.py          coupling and slip rate of the 15 rivers (15 s) -> results/coupling.csv
topo2fault/
  inversion.py           river-profile inversion and fault geometry
  cycle.py               earthquake-cycle forward model: fault-bend-fold velocity, fault and axial-surface dislocations
  coupling.py            joint fit of coupling and slip rate to horizontal and vertical geodetic rates
  rivers.py, geodesy.py  loaders for the data below
earthquake_cycle.ipynb   tutorial: the earthquake-cycle dislocation model from scratch
snap_rivers.py           snapped the picked channel polylines to the DEM flow network
data/
  normals.csv            MFT-normal sections 1-15
  rivers/river_NN.csv    snapped channels (river_NN_orig.csv: picked polylines)
  profiles/river_NN.csv  inversion input: distance x from the MFT along the section, distance s along the channel,
                         elevation z, drainage area A
  geodesy/river_NN.npz   geodetic rates projected on each section, with the covariance of the continuous rates
```

`python run_table1.py` and `python run_coupling.py` reproduce Table 1 and the coupling fits of the paper. The Python dependencies are in `requirements.txt`; `snap_rivers.py` also needs `rasterio`, `topotoolbox` and the Copernicus GLO-30 DEM.

## Data

Channel elevations are from the Copernicus GLO-30 DEM ([doi:10.5270/ESA-c5d3d65](https://doi.org/10.5270/ESA-c5d3d65)) and drainage areas from HydroRIVERS ([Lehner & Grill, 2013](https://doi.org/10.1002/hyp.9740)). The geodetic rates are India-fixed horizontal GNSS velocities ([Panda et al., 2024](https://doi.org/10.1029/2024JB029819), Data Set S1), three-dimensional GNSS vertical velocities and GNSS-tied Sentinel-1 InSAR ([Elliott et al., 2026](https://doi.org/10.1016/j.rse.2026.115320)), and pre-Gorkha leveling ([Jackson & Bilham, 1994](https://doi.org/10.1029/94JB00714)); `data/geodesy` holds only what was projected from them onto the river sections.
