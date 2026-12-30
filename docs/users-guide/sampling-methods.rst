.. _sampling_methods_ways_to_run :

Sampling Methods
________________

ActivitySim supports multiple sampling methods for ``activitysim.core.interaction_sample``.
These methods affect how sampled choice sets are constructed for models such as destination
and location choice.

Available methods are:

* ``inverse_cdf``: importance sampling with replacement using probabilities and uniform draws
* ``eet``: importance sampling with replacement using explicit error-term draws
* ``poisson``: independent Poisson inclusion sampling using probabilities

Default behavior depends on the global simulation method setting:

* if ``use_explicit_error_terms: False``, the default sampling method is ``inverse_cdf``
* if ``use_explicit_error_terms: True``, the default sampling method is ``poisson``

However, any method can be used with either simulation method and can be set
globally in the settings:

.. code-block:: yaml

  sample_method: "poisson"

To override the default for a particular model, set the component's compute settings:

.. code-block:: yaml

  compute_settings:
    sample_method: eet

This override applies only to ``interaction_sample``. It does not change how final choices
are simulated elsewhere in ActivitySim.

Practical differences:

* ``inverse_cdf`` and ``eet`` both sample with replacement, so duplicated sampled alternatives
  are possible and their aggregate sampled shares track repeated-draw MNL behavior more closely.
* ``poisson`` samples alternatives by inclusion probability, so each sampled alternative appears
  at most once per chooser. This can change raw sampled shares in highly peaked cases, even though
  the downstream sampling correction remains well defined.
* ``inverse_cdf`` is the fastest method, followed by ``poisson``, with ``eet`` being the slowest.
  However, for models like location choice, most runtime comes from logsum calculations and the
  total difference between ``inverse_cdf`` and ``poisson`` sampling is usually very small.
* ``poisson`` is the current default when running with simulation method explicit error terms
  because it avoids repeated chooser-by-alternative explicit-error draws during sampling while
  still providing improved noise reduction compared to inverse-CDF sampling.

Choosing Among Every Zone
~~~~~~~~~~~~~~~~~~~~~~~~~

Destination and location choice models can also do without a sample, and choose among every zone
that has a size:

.. code-block:: yaml

  disable_destination_sampling: True

By itself, this makes a table with a row for each chooser and zone, which takes much more time and
memory. Compiled loops can make the same choices without that table:

.. code-block:: yaml

  disable_destination_sampling: True
  destination_kernel: True

Nothing else has to change: specs, preprocessors, coefficients and nests are read as they are. What
depends only on zones, such as the skims from a home zone to every zone, is worked out once and shared
by all choosers. The loops are compiled the first time that a machine uses them, not for each model,
and work with or without ``sharrow``.

* The choices are the ones that ``disable_destination_sampling`` makes by itself, with the same random
  numbers, with and without explicit error terms.
* They are not the ones that a sample leads to. A correction for sampling makes a sample stand for
  every zone on average, but not exactly, so check the calibration of trip lengths before using this
  in an application.
* Location choice logsums are the unbiased ones, as with ``poisson`` sampling. The ones from
  ``inverse_cdf`` and ``eet`` samples are higher by about ``log(SAMPLE_SIZE)``, which matters where
  a later model uses them.
* ``destination_kernel_gigabytes`` limits the memory for zone tables, for each process.
* In models with two zone systems, choosers get one small zone (MAZ) in each big one (TAZ), drawn by
  size, and choose among these. With ``want_dest_choice_presampling: False`` they choose among all
  small zones, which takes more time.
* Park and ride lots in the logsums of destination choice (``include_pnr_for_logsums``) are the ones
  that the regular code draws for each chooser and zone.
* Models with three zone systems and sample tables of destination choice are not supported. Neither are
  formulas that mix choosers and zones in a way that can't be separated, such as
  ``np.sqrt(df.income * skims['DIST'])``. The run then stops with a message that names the formula.
* Estimation, disaggregate accessibilities and tour origin and destination choice use the regular
  code. No trace files are written for the choices that the compiled loops make.

For implementation details and runtime considerations, see :doc:`/dev-guide/sampling-methods`.
