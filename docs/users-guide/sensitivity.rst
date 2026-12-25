.. _sensitivity:

===================
Sensitivity Testing
===================

How does the model respond when fares double, or when twice as many people live
downtown? Sensitivity testing runs the model many times with different inputs, and
reports what the outputs do. Use it to see whether a model responds to policy the way
it should, before the model is used to answer a policy question.

You say which inputs to vary, over which range, and which outputs to report.
ActivitySim does the rest:

1. It runs the model as it is today.
2. It changes one input at a time, from its lowest to its highest value.
3. It changes every input at once, in many different mixes.
4. It makes a **meta-model** from those: a formula that gives nearly the model's
   outputs, at once instead of after a run. It shows how much each input matters, and
   what leads to a result that you ask about.
5. It runs the model a few more times, to see how close the meta-model is.
6. It writes a report, one web page, and a table with every run.

The report says what the model does. Whether that is right is for you to judge.


Quick Start
===========

Try it with the MTC example:

.. code-block:: bash

   cd activitysim/examples/prototype_mtc
   activitysim run -c configs_sensitivity -c configs -d data -o output

It has 4 inputs and makes about 60 runs, which takes about an hour. For a first look in
a quarter of the time, set ``together: 0`` in ``configs_sensitivity/sensitivity.yaml``.

For your own model:

1. Make a folder, such as ``configs_sensitivity``, with a file ``sensitivity.yaml``:

   .. code-block:: yaml

      enable: True

      scope:
        name: Parking and transit
        desc: What parking prices and waits for transit do to how people travel

      settings:                         # for every run, on top of settings.yaml
        households_sample_size: 5000

      inputs:
        parking cost:
          ptype: lever                  # something policy sets
          desc: Times today's daily parking cost
          min: 0
          max: 3
          address: {file: land_use.csv, column: PRKCST}
        transit wait:
          ptype: lever
          desc: Times today's first and transfer waits
          min: 0.5
          max: 2
          address: {file: skims.omx, matrix: ["*_IWAIT__*", "*_XWAIT__*"]}

      outputs:
        cars per household:
          address: households.auto_ownership.mean()
        transit tours:
          desc: Share of tours
          address: tours.tour_mode.str.contains("^(?:WALK|DRIVE)_").mean()

      what_leads_to:
        - transit tours < 0.25

2. Put that folder in front of the model's own configs, and run the model as usual:

   .. code-block:: bash

      activitysim run -c configs_sensitivity -c configs -d data -o output

3. Open ``output/sensitivity/report.html``.

No special command is needed. When ``sensitivity.yaml`` is there with ``enable: True``,
the tests run instead of the model. If they stop halfway, the same command does only
what is left. Your model's own files are never changed.

The model has to write its final tables as CSV or Parquet: the step ``write_tables``,
and ``output_tables`` with ``h5_store: False``.


Choosing Inputs
===============

An input's ``address`` says where it is in the model's files, and ``min`` and ``max``
what range to try. There are four kinds:

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - What it is
     - Address
     - What the value does
   * - A setting in a YAML file
     - ``{file: tour_mode_choice.yaml, setting: CONSTANTS.costPerMile}``
     - Takes the setting's place
   * - A row in a CSV config file, such as a coefficient
     - ``{file: auto_ownership_coefficients.csv, row: coef_cars1_asc}``
     - Takes the place of the number in the column ``value``. Add ``column`` for another
       column
   * - A column in a data table
     - ``{file: land_use.csv, column: PRKCST, where: "TAZ < 50"}``
     - Multiplies the numbers. ``where`` is optional, and picks rows
   * - Travel times, costs or distances
     - ``{file: skims.omx, matrix: "*_FARE__*"}``
     - Multiplies the matrices. ``*`` stands for any text

- To do something else with the value, add ``change``: ``set``, ``multiply``,
  ``divide`` or ``add``. Dividing transit waits by 2 makes service twice as frequent.
- Today's value is read from the model, so you don't give it. For a value that
  multiplies, it is 1. It has to be from ``min`` to ``max``.
- If the same number is in several files, give a list of addresses. ActivitySim warns
  when another file has the same setting with the same value.
- A list also keeps together what goes together. For more people in a zone, multiply its
  households and its population with one input.
- An input changes numbers. It doesn't add rows, such as new households.

More about an input:

.. list-table::
   :header-rows: 1
   :widths: 15 15 70

   * - Field
     - Default
     - Description
   * - ``ptype``
     - *required*
     - ``lever`` for something policy sets, ``uncertainty`` for something nobody
       controls, such as fuel prices. It is only a label in the report.
   * - ``desc``
     -
     - What the value means, for the report.
   * - ``dtype``
     - ``float``
     - ``int`` for whole numbers, ``bool`` for True and False, or ``cat`` for a list of
       ``values`` to try, such as file names.
   * - ``dist``
     - ``uniform``
     - Which values are likelier when every input varies: ``uniform``, ``triangle`` or
       ``pert``. ``{name: pert, peak: 20}`` puts most of them near 20.
   * - ``corr``
     -
     - Inputs that go up together: ``{income: 0.6}``. From -1 to 1. A negative number is
       for one that goes down as the other goes up.


Choosing Outputs
================

An output's ``address`` is a pandas expression with the model's final tables, by the
names that ``output_tables`` gives them:

.. code-block:: yaml

   outputs:
     cars per household:
       address: households.auto_ownership.mean()
     tours by mode:               # one output for each mode
       address: tours.tour_mode.value_counts(normalize=True)
     miles driven per person:     # with distances from the run's own skims
       address: >-
         skim("SOV_DIST__MD", trips.origin, trips.destination)[
         trips.trip_mode.str.startswith("DRIVEALONE")].sum() / len(persons)

``skim(matrix, from, to)`` looks up each trip in the OMX files. If an expression has a
mistake, the tests stop after the first run and say which columns there are. Correct it
and run the same command: the first run is not made again.

``what_leads_to`` lists results to find the causes of: an output, ``<`` or ``>``, and a
number. For one of several, use both names: ``"tours by mode: WALK > 0.5"``.


How Many Runs
=============

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - ``runs:``
     - Default
     - Description
   * - ``one_at_a_time``
     - ``4``
     - Values to try for each input, from ``min`` to ``max``. 0 leaves this part out.
   * - ``together``
     - 10 for each input
     - Runs with every input varied. 0 leaves out this part and the meta-model.
   * - ``checks``
     - ``6``
     - More runs, to test the meta-model with.
   * - ``at_once``
     - ``1``
     - Runs at the same time. Each takes the memory and the processes of a normal run.
   * - ``keep_outputs``
     - ``False``
     - Keep every run's output folder. If not, only the outputs that you asked for are
       kept, and the disk doesn't fill up.

With 4 inputs that is up to 63 runs, so start small: a sample of households, and
``together: 0`` for a first look. After the first run, the log says about how long the
rest will take. ``random_seed`` decides the mixes of inputs. The model's own random
numbers are the same in every run, so differences come from the inputs.

A small sample of households makes small effects hard to see. If a line in the report
goes up and down without a reason, try more households.

**Many processes.** ``-m`` works as usual, and every run then uses that many processes.

**Sharrow.** A new value of an input makes sharrow compile again only when an expression
in the model names that input, such as ``costPerMile``. Compiling can take longer than
the rest of the run. Changed tables, travel times and most coefficients don't need it.
ActivitySim says before it starts which inputs do. For a small model or a small sample,
``sharrow: False`` under ``settings`` can be faster, with the same results.


Reading the Report
==================

- **Does it respond as expected?** compares the responses with your rules, if there are
  any. See `Expected Responses`_.
- **Worth a look** lists what stands out: outputs that at least double or halve, those
  that go up and then down, inputs that do nothing, and runs that failed.
- **What leads to the results you asked about** gives the values of the inputs that a
  result mostly happens with, and how often that was right in real runs.
- **The meta-model** has a table with how much each input matters for each output, and
  how close the meta-model is to the model. An output for which it usually misses by
  more than 10% of the range is marked weak: take what it says there as a hint.
- **One input at a time** has a small chart for each input and output.
- **All inputs varied at once** has the lowest and highest value of every output.

These are parts of the report of the MWCOG example, with six of its eleven outputs in
the table. `Two Examples`_ explains the example, and has the charts with one input at a
time.

.. image:: ../images/sensitivity-report-top.png
   :width: 600
   :alt: The start of the report, with what stands out and what leads to more than one car per household

.. image:: ../images/sensitivity-report-meta-model.png
   :alt: How much each input matters for each output, and how close the meta-model is to the model

Everything is in ``output/sensitivity``:

.. list-table::
   :widths: 30 70

   * - ``report.html``
     - The report. It needs no other files, so it can be sent as it is.
   * - ``results.csv``
     - Every run, with its inputs and outputs.
   * - ``runs/``
     - A folder for each run, with its changed files, its log ``run.log`` and its
       outputs.

If a run fails, the report has the reason, and ``run.log`` has the details. If the model
fails with one input at its lowest or highest value, the runs with every input varied
are left out, because many of those would fail too.


Two Examples
============

In the first one the model responds the way one would expect. In the second one it
doesn't, and the tests show where. Both are examples that come with ActivitySim, and
**not the agencies' production models**.

What works: auto operating cost in the MTC example
--------------------------------------------------

Do people drive less when driving costs more? Auto operating cost is what a mile costs
the driver, for fuel and upkeep. In this model it is the setting ``costPerMile``. Both
mode choice models have it in a file of their own, so one input changes the two together.

This is the example with the full Bay Area. In the small MTC example trips are too short
for the cost of a mile to matter much. This command makes the folder
``prototype_mtc_full`` with the model, and downloads its data, about 1 GB. A run needs
about 9 GB of memory.

.. code-block:: bash

   activitysim create -e prototype_mtc_full -d .

This is the whole ``sensitivity.yaml``. It goes in a folder ``configs_sensitivity`` in
there, and is run as in the `Quick Start`_:

.. code-block:: yaml

   enable: True

   scope:
     name: Auto operating cost, full Bay Area

   settings:
     households_sample_size: 10000

   runs:
     one_at_a_time: 4     # 10, 20, 30 and 40 cents
     together: 0          # with one input there is nothing to mix

   inputs:
     auto operating cost:
       ptype: uncertainty
       desc: Cents per mile, for fuel and upkeep
       min: 10
       max: 40
       address:
         - {file: tour_mode_choice.yaml, setting: CONSTANTS.costPerMile}
         - {file: trip_mode_choice.yaml, setting: CONSTANTS.costPerMile}

   outputs:
     miles driven per person:
       desc: Drive-alone trips, in midday distances
       address: >-
         skim("SOV_DIST__MD", trips.origin, trips.destination)[
         trips.trip_mode.str.startswith("DRIVEALONE")].sum() / len(persons)
     drive-alone tours:
       desc: Share of tours
       address: tours.tour_mode.str.startswith("DRIVEALONE").mean()
     shared-ride tours:
       desc: Share of tours
       address: tours.tour_mode.str.startswith("SHARED").mean()
     transit tours:
       desc: Share of tours, walking or driving to transit
       address: tours.tour_mode.str.contains("^(?:WALK|DRIVE)_").mean()
     walk and bike tours:
       desc: Share of tours
       address: tours.tour_mode.isin(["WALK", "BIKE"]).mean()

.. list-table::
   :header-rows: 1
   :widths: 25 15 15 15 15 15

   * - Auto operating cost, a mile
     - Miles driven per person
     - Drive-alone tours
     - Shared-ride tours
     - Transit tours
     - Walk and bike tours
   * - 10 cents
     - 12.1
     - 38.3%
     - 41.6%
     - 8.2%
     - 9.0%
   * - 18.29 cents, today's
     - 11.1
     - 37.8%
     - 40.5%
     - 9.1%
     - 9.6%
   * - 20 cents
     - 10.9
     - 37.7%
     - 40.2%
     - 9.3%
     - 9.7%
   * - 30 cents
     - 9.8
     - 36.8%
     - 39.1%
     - 10.3%
     - 10.6%
   * - 40 cents
     - 8.9
     - 35.8%
     - 37.8%
     - 11.4%
     - 11.6%

.. image:: ../images/sensitivity-report-auto-operating-cost.png
   :width: 520
   :alt: As auto operating cost goes up, miles driven, drive-alone tours and shared-ride tours fall, and transit, walk and bike tours rise

**This is what one would expect.** At every step up in cost, people drive fewer miles,
make fewer tours by car, alone or sharing a ride, and make more by transit, on foot and
by bike.

The size is reasonable too. From today's cost to 20 cents is 9% more, and takes 2% off
the miles driven, an elasticity of -0.19. Over the whole range it is between -0.15 and
-0.28. British guidance for testing models expects -0.15 to -0.35 (`TAG Unit M2.1
<https://www.gov.uk/government/publications/tag-unit-m2-1-variable-demand-modelling>`_).
That is for all car miles and the cost of fuel alone. Here it is the miles of drive-alone
trips, and the cost has upkeep in it, so the two are close but not the same measure.

What to look into: more people and car ownership in the MWCOG example
---------------------------------------------------------------------

What happens to car ownership when more people live in the same place? This input
multiplies the households and the population of every zone. Jobs and land stay as they
are, so every zone gets denser. The whole file is
``examples/prototype_mwcog/configs_sensitivity/sensitivity.yaml``.

.. code-block:: yaml

   people and households:
     ptype: lever
     desc: Times today's in every zone, with the same jobs and land, so zones get denser
     min: 1
     max: 3
     address:
       - {file: LU_taz3722_rnd91a_2018_adj_enrollment.csv, column: HH}
       - {file: LU_taz3722_rnd91a_2018_adj_enrollment.csv, column: HHPOP}
       - {file: LU_taz3722_rnd91a_2018_adj_enrollment.csv, column: GQPOP}
       - {file: LU_taz3722_rnd91a_2018_adj_enrollment.csv, column: TOTPOP}

.. list-table::
   :header-rows: 1
   :widths: 28 24 24 24

   * - People and households
     - Cars per household
     - Tours driven alone
     - Tours walked
   * - Today's
     - 0.77
     - 12%
     - 61%
   * - 1.5 times
     - 0.94
     - 10%
     - 68%
   * - 2 times
     - 1.07
     - 8%
     - 73%
   * - 2.5 times
     - 1.15
     - 7%
     - 76%
   * - 3 times
     - 1.22
     - 7%
     - 78%

.. image:: ../images/sensitivity-report-one-input.png
   :alt: A small chart for each input and output. In the first column, cars per household go up as people and households do

The first column of the picture has these runs, and the top left chart is cars per
household. The other columns are the other inputs of the example.

People drive less in a denser place, which is what one would expect. But with half again
as many people and households, each household owns 22% more cars, and with three times as
many, 58% more. The share of households with two cars goes from 24% to 55%. That is not
what one would expect.

**Potential issue identified:** in ``auto_ownership_coeffs.csv``, the coefficient
``coef_cars2_density_10_up_no_workers`` is +0.22, so in places that are already dense,
more density makes a second car more attractive. The expressions use it for households
with workers too, while the one for them, ``coef_cars2_density_10_up_workers``, is -0.11
and is not used. With -0.11 in both, cars per household go down as people move in: 0.48,
0.46, 0.45, 0.45 and 0.44 for the five rows of the table. Today's number changes too,
from 0.77 to 0.48, so the model would then need calibrating again.

The new residents don't have to be in the population file to see this. Each household
chooses its cars by itself, and what it sees of its neighbors is the zone's totals. With
twice the people and households in the zones, cars per household are 1.07 with today's
population file, and the same with a copy of every household added to it. The trend is the
same if jobs and school places grow too: 1.39 cars per household at three times today's.
Travel times by road stay as they are today, so busier roads are not in these numbers.

A model can match today's numbers and still have an issue like this, as it only shows
when more people move in.


Expected Responses
==================

A model can match every count and survey of today, and still go the wrong way when
something changes. You often know which way it should go. Say so under ``expect``, and
the report tells whether the model does it:

.. code-block:: yaml

   expect:
     - when: people and households     # an input: when only this one goes up...
       then: cars per household        # ...what this output should do
       goes: down                      # up, down, not up or not down
     - when: parking cost
       then: transit tours
       goes: up
       elasticity: [0.02, 0.4]         # optional: how large
       source: Our 2023 parking study  # optional: where the rule is from

The result is ``as expected``, ``wrong way``, ``both ways``, or ``no response`` when the
output changes by less than 1% of today's value. It is in the report, in the log, and in
``expectations.csv``.

An ``elasticity`` is the percent that the output changes for each percent that the input
goes up, close to today's value. Give one only where there is evidence for it. A size
outside the range is something to look at, not a failure.


Checking One Step
=================

After estimating or calibrating a step, its responses can be checked at once, without
whole runs. With ``only_steps``, each test starts from a finished run in the output
folder, and runs only the steps you name, with the same random numbers.

1. Run the model once, up to the step or further, with ``checkpoints: True`` and one
   process. A run in estimation mode will do: its homes are those of the survey. So will
   a :ref:`calibration <calibration>`.
2. Keep the rules for the whole model in one ``sensitivity.yaml``, and say at each output
   which step it comes from:

   .. code-block:: yaml

      outputs:
        cars per household:
          step: auto_ownership_simulate
          address: households.auto_ownership.mean()

3. For each step to check, make a folder with a small ``sensitivity.yaml``:

   .. code-block:: yaml

      inherit_settings: True
      runs:
        only_steps: [initialize_landuse, auto_ownership_simulate]

4. Put it in front, with the output folder of the finished run:

   .. code-block:: bash

      activitysim run -c check_cars -c rules -c configs -d data -o output

Outputs and rules of other steps are left out, and so are inputs that no rule left is
about. The finished run isn't changed, so the coefficients can be changed, and the check
repeated, as often as needed.

- When an input changes a data table, also name the step that reads it, such as
  ``initialize_landuse`` for a density. Steps that come earlier in the model run from the
  model's own files, and only the columns that the input changes there go into the
  finished run's tables.
- The rest of the model stays as it was in the finished run. A change that reaches a step
  by way of others, such as fares by way of where people work, needs whole runs.
- Each test takes the time of the steps you name, and of reading the travel times. For a
  few thousand homes in a small model, that is some seconds.
- A wrong response says that something is wrong, not what. Look first for mistakes in the
  data and units, then estimate again.


How It Works
============

Each test is a normal ActivitySim run in a program of its own, with a small configs and
data folder in front of the model's own. Those folders have only the files that differ.
So any input can change, and one run can't affect another.

The mixes of inputs are a Latin hypercube, which spreads a small number of runs evenly
over every range, with the links of ``corr`` put in by reordering (Iman and Conover).
The meta-model is a Gaussian process for each output. How much each input matters is its
total Sobol index, scaled so that a row adds up to 100%. What leads to a result is found
with PRIM, the patient rule induction method.

The names of the fields follow the scope files of `TMIP-EMAT
<https://tmip-emat.github.io/>`_, which has more methods for exploring uncertainty.
TMIP-EMAT isn't needed to run these tests.

Whole runs can't be combined with :ref:`calibration <calibration>`: set
``enable: False`` in one of the two files. With ``only_steps`` that isn't needed. The
tests leave calibration out.
