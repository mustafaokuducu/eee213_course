---
title: EEE213 Term Project
---

<div class="projects">
  <section class="project numerical">
    <div class="project-band">Numerical problem</div>
    <img src="figures/newton_convergence.png" alt="Largest residual against Newton iteration, falling from 1.56e-3 A to 4.20e-16 A in 4 iterations">
    <div class="project-body">
      <h2>Two-diode circuit</h2>
      <div class="stats">
        <div class="stat"><span class="stat-value">0.691903 V</span><span class="stat-label">V1, node 1</span></div>
        <div class="stat"><span class="stat-value">5</span><span class="stat-label">Newton iterations</span></div>
        <div class="stat"><span class="stat-value">1.9e-13 V</span><span class="stat-label">bisection agreement</span></div>
      </div>
      <p><strong>Abstract.</strong> A 5 V source feeds two silicon diodes through two 1 kΩ resistors; the node voltages follow from two non-linear Kirchhoff current-law equations. Newton's method with a hand-derived 2×2 Jacobian, started at (0.7, 0.6) V, converges quadratically in 5 iterations to V1 = 0.691903 V and V2 = 0.594530 V. A finite-difference check confirms the Jacobian within 4.31 × 10⁻⁶ A/V, and bisection on a reduced equation agrees within 1.9 × 10⁻¹³ V. Limitation: the diode parameters are assumed, not measured.</p>
      <a class="button" href="numerical.html">Open the numerical page →</a>
    </div>
  </section>
  <section class="project model">
    <div class="project-band">Data and model</div>
    <img src="figures/model_comparison.png" alt="Cross-validation and test MAE of the dummy, polynomial regression, k-nearest neighbours and random forest; random forest has the lowest test MAE, 14966 kWh/person">
    <div class="project-body">
      <h2>Energy use per person</h2>
      <div class="stats">
        <div class="stat"><span class="stat-value">3 models</span><span class="stat-label">+ dummy baseline</span></div>
        <div class="stat"><span class="stat-value">14966</span><span class="stat-label">test MAE, kWh/person</span></div>
        <div class="stat"><span class="stat-value">−54 %</span><span class="stat-label">error vs. dummy</span></div>
      </div>
      <p><strong>Abstract.</strong> Primary energy use per person (kWh/person) is predicted from seven indicators for 154 countries, 2000–2020, with whole countries held out for testing. Polynomial regression, k-nearest neighbours and a random forest are tuned with 5-fold cross-validation grouped by country. The random forest has the lowest cross-validated error (9566 ± 1609 kWh/person) and a test MAE of 14966 kWh/person, 54 % lower than the dummy baseline; GDP per person is the most important feature. Limitation: oil and gas exporters such as Qatar are strongly under-predicted.</p>
      <a class="button" href="model.html">Open the model page →</a>
    </div>
  </section>
</div>

<div class="more">
  <a href="presentation.html"><strong>Week 10 slides</strong><span>Polynomial regression, method #2</span></a>
  <a href="code.html"><strong>Code and statement</strong><span>How to run, references, AI-use statement</span></a>
</div>
