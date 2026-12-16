# EEE213 Term Project — Mustafa Okuducu

*Numerical problem: two-diode circuit (Newton's method, 2×2 Jacobian) · Model: primary energy use per person from country indicators (Global Data on Sustainable Energy, Kaggle) · Week 10 method: polynomial regression*

## Abstracts

**Numerical problem.** A 5 V source feeds two silicon diodes through two 1 kΩ resistors; the node voltages follow from two non-linear Kirchhoff current-law equations. Newton's method with a hand-derived 2×2 Jacobian, started at (0.7, 0.6) V, converges quadratically in 5 iterations to V1 = 0.691903 V and V2 = 0.594530 V. A finite-difference check confirms the Jacobian within 4.31 × 10⁻⁶ A/V, and bisection on a reduced equation agrees within 1.9 × 10⁻¹³ V. Limitation: the diode parameters are assumed, not measured.

**Model.** Primary energy use per person (kWh/person) is predicted from seven indicators for 154 countries, 2000–2020, with whole countries held out for testing. Polynomial regression, k-nearest neighbours and a random forest are tuned with 5-fold cross-validation grouped by country. The random forest has the lowest cross-validated error (9566 ± 1609 kWh/person) and a test MAE of 14966 kWh/person, 54 % lower than the dummy baseline; GDP per person is the most important feature. Limitation: oil and gas exporters such as Qatar are strongly under-predicted.

## Pages
- [Numerical problem](numerical.md)
- [Data and model](model.md)
- [Presentation](presentation.md)
- [Code and statement](code.md)
