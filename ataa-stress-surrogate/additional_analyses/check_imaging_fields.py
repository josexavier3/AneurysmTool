"""Check all retained imaging stress targets against the archived svFSI states.

Usage: python check_imaging_fields.py PREPARED_ARCHIVE RAW_7.PSdatabase
No subject identifiers, coordinates or per-state arrays are written.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLPolyDataReader, vtkXMLUnstructuredGridReader


def surface_points(path):
    reader = vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    assert not reader.GetErrorCode() and reader.GetOutput().GetNumberOfPoints() == 1354
    return vtk_to_numpy(reader.GetOutput().GetPoints().GetData()).copy()


def check(archive, raw):
    cat = pd.read_csv(raw / '2.Simulations/simulations_inputs.txt', skiprows=1, header=None)
    root = archive / '7.PSdatabase/3.Inputs_outputs'
    x = np.loadtxt(root / 'ps_sim_inputs_coupled.txt', delimiter=',')
    y = np.loadtxt(root / 'ps_sim_outputs_coupled.txt', delimiter=',')
    np.testing.assert_array_equal(x[:, :9], np.repeat(cat.iloc[:, 4:13], 20, axis=0))
    keep = np.isfinite(y).all(1).reshape(len(cat), 20)
    # Entire geometries are excluded when failed.
    assert keep.all(1).sum() == 87 and keep.sum() == 1740
    worst, count = 0., 0
    for i in np.flatnonzero(keep.all(1)):
        case = raw / '2.Simulations' / cat.iloc[i, 1]
        deck = (case / 'csm.inp').read_text()
        prestress = (case / 'prestress.inp').read_text()
        for inp in (deck, prestress):
            assert all(t in inp for t in ['Constitutive model: nHK', 'Dilational penalty model: ST91',
                                          'Follower pressure load: f', 'Poisson ratio: 0.49'])
            assert inp.count('Type: Dir') == inp.count('Value: 0.0') == 2
        assert 'Density: 1.12' in deck and 'prestress_res_010.vtu' in deck
        assert 'Density: 0.001' in prestress
        assert f'Elasticity modulus: {x[20*i, 7]:.2e}' in deck
        assert f'Elasticity modulus: {10*x[20*i, 7]:.2e}' in prestress
        history = np.loadtxt(case / 'pressure.txt', skiprows=2)
        np.testing.assert_array_equal(history[5::5, 1], x[20*i:20*i+20, 9])
        pts = surface_points(raw / '0.Geometries' / f'{cat.iloc[i, 3]}.vtp')
        for j, step in enumerate(range(42, 81, 2)):
            reader = vtkXMLUnstructuredGridReader()
            reader.SetFileName(str(case / 'sim_res' / f'sim_res_{step:03d}.vtu'))
            reader.UpdateInformation()
            reader.GetPointDataArraySelection().DisableAllArrays()
            reader.SetPointArrayStatus('Stress', 1)
            reader.Update()
            volume = reader.GetOutput()
            assert not reader.GetErrorCode() and volume.GetNumberOfPoints()
            if j == 0:
                tree = cKDTree(vtk_to_numpy(volume.GetPoints().GetData()))
                _, nodes = tree.query(pts)
            stress = vtk_to_numpy(volume.GetPointData().GetArray('Stress'))[nodes]
            ref = y[20*i + j, :8124].reshape(1354, 6)
            np.testing.assert_allclose(stress, ref, rtol=0, atol=0.02)
            worst = max(worst, float(np.max(np.abs(stress - ref))))
            count += 1
        print(f'{count} states checked, max difference {worst:g} dyn/cm^2', flush=True)


if __name__ == '__main__':
    check(*map(Path, sys.argv[1:]))
