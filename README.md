# Data Center Alley: how much load, how well can we forecast it, and how much more fits?

Northern Virginia (Dominion's zone in the PJM grid) is the world's largest data-center market. This
project uses free public data (EIA-930 hourly demand via PUDL, Open-Meteo weather) to answer:

- **A. Measure:** how much extra load has Dominion's zone added beyond weather and the normal economy?
- **B. Forecast:** how well can tomorrow's hourly load be forecast, with an honest low/middle/high range?
- **C. Headroom:** how much new data-center load fits if it accepts curtailment in a few hours a year?

Work in progress: the code is being added module by module under `dcload/`, starting with the
shared settings in `dcload/config.py`.

## Author

Kunal Chavan
