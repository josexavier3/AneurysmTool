# Additional analyses

This folder holds source code and aggregate outputs for the additional analyses reported in the article. Until version 1.1.0 they were distributed separately as File S1. It includes no meshes, individual simulation inputs, state-level measurements, fitted weights or participant identifiers. The two JSON summaries are readable without the underlying data. Recomputing results requires authorised access to the private study inputs; the data availability statement in the article explains the request procedure.

## Inputs and software

The scripts import the `ataa_surrogate` package from the `src` directory of this component, so run them from a full checkout of `ataa-stress-surrogate`. The additional analyses used Python 3.14.8 with PyTorch 2.13.0 on CPU, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, pandas 3.0.6 and Matplotlib 3.11.2. The optional raw-field check also needs the VTK Python bindings. The original model training used different versions, as documented in the article. Numerical rounding and CPU implementations can affect fits.

The private frozen run i07_convert_split_20260821 is RUN. Its SHA256SUMS digest is 09992d25d2f19dd3311818174e88ed762e0ee701e8a47ddc8faad9360d758cfd. In addition to the grouped split, training target matrix and boundary mask, the analysis uses the primary principal and peak CSVs, the five prediction arrays, model weights and fitted scalers. ARCHIVE is the prepared archive containing 3.Inputs_Outputs and 7.PSdatabase/3.Inputs_outputs. IMAGING is the original 7.PSdatabase folder with surfaces, simulations and solver inputs. Replace the capitalised paths in the commands below, which run from the component root. Each output directory must be new and private.

    python additional_analyses/transfer_check.py RUN ARCHIVE NEW_TRANSFER_DIRECTORY
    python additional_analyses/fig_transfer_checks.py NEW_TRANSFER_DIRECTORY
    python additional_analyses/stress_only_check.py RUN ARCHIVE NEW_STRESS_DIRECTORY
    python additional_analyses/check_imaging_fields.py ARCHIVE IMAGING

The first command refits the 64-mode quadratic comparator, checks the grouped partition, compares the per-state principal stress errors with the frozen outputs and computes geometry medians and empirical band coverage. The second writes Figures 5 and 8 of the article into this folder. The third fits the single stress-only comparator with seed 42, then reloads the selected checkpoint to evaluate both domains. The last command checks the archived imaging fields and input settings.

## Interpretation

The keys grouped and patient denote held-out synthetic states and imaging-derived states, respectively. Neither is an external patient validation cohort. The paired difference is the DNN median minus quadratic POD median for each geometry. The stress endpoint Q is the unweighted spatial 95th percentile of the largest eigenvalue of the second Piola–Kirchhoff stress at the 1,271 interior nodes. Spread is the population standard deviation of five member values of Q. Stress magnitudes are in kPa.

In transfer_summary.json, raw uses 1.96 times the spread. Fixed and rescaled use the empirical 95th percentile of the absolute error and the error-to-spread ratio, respectively, on the pooled synthetic test states. Both use the same synthetic data for fitting and descriptive coverage. Matched assigns all states within a domain the mean rescaled half-width in that domain. No imaging target was used to set these widths. Coverage counts loading states. Rho ranks the geometry medians of spread and absolute error. stress_only_summary.json includes the one-based selected epoch, validation loss history and median per-state metrics. Run-specific private outputs must remain under the approved access conditions.
