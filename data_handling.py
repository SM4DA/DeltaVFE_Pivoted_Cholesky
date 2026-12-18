import numpy as np
import os
import pandas as pd
import scipy
import tarfile
import urllib.request

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo


def sort_coulomb_matrices_row_norm(X_cm):
    """
    Sort Coulomb matrix.

    :param X_cm: unsorted Coulomb matrix
    :return: Sorted Coulomb matrix.
    """
    X_cm = np.asarray(X_cm)
    n, a, b = X_cm.shape
    assert a == b, "Coulomb matrices must be square."

    Xs = np.empty_like(X_cm)
    for i in range(n):
        M = X_cm[i]
        norms = np.linalg.norm(M, axis=1)
        perm = np.argsort(-norms)
        Xs[i] = M[np.ix_(perm, perm)]
    return Xs


def prepare_qm7(test_size: float = 0.2, random_state: int = 0):
    """
    Dataset preparation for QM7 (atomization energies, kcal/mol; 7165 molecules). Features: Coulomb matrices sorted by
    row norm, upper triangle (276 features). Random train/test split as for the other datasets (default 80/20,
    random_state=0); inputs are standardized with training statistics.

    :param test_size (float): fraction of the molecules used for testing.
    :param random_state (int): seed of the split.
    :return: dataset split into train and test, i.e. X_train, X_test, y_train, y_test (y in kcal/mol; it is
             standardized in core.run_full_experiment).
    """
    os.makedirs("Plots", exist_ok=True)
    os.makedirs("Data/QM7", exist_ok=True)

    url = "http://quantum-machine.org/data/qm7.mat"
    if not os.path.exists("qm7.mat"):
        urllib.request.urlretrieve(url, "qm7.mat")

    data = scipy.io.loadmat("qm7.mat")
    X_cm = data["X"]  # (n, 23, 23)
    y_raw = data["T"].reshape(-1).astype(np.float64)
    n, a, _ = X_cm.shape

    X_cm_sorted = sort_coulomb_matrices_row_norm(X_cm)
    tri_u = np.triu_indices(a)
    X_raw = X_cm_sorted[:, tri_u[0], tri_u[1]].astype(np.float64)

    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X_raw, y_raw, test_size=test_size,
                                                                        random_state=random_state)
    print(f"QM7: train n={X_train_raw.shape[0]}, test n={X_test_raw.shape[0]}, d={X_raw.shape[1]}")

    scalerX = StandardScaler()
    X_train = scalerX.fit_transform(X_train_raw)
    X_test = scalerX.transform(X_test_raw)
    return X_train, X_test, y_train_raw, y_test_raw


def prepare_abalone():
    """
    Dataset preparation for the Abalone dataset.

    :return: dataset split into train and text, i.e. X_train, X_test, y_train, y_test.
    """
    os.makedirs("Plots", exist_ok=True)
    os.makedirs("Data/Abalone", exist_ok=True)

    abalone = fetch_ucirepo(id=1)
    X_df = abalone.data.features
    y_df = abalone.data.targets

    y = y_df.values.reshape(-1).astype(np.float64)

    # One-hot encode Sex
    X_df_enc = pd.get_dummies(X_df, columns=["Sex"], drop_first=True)
    X = X_df_enc.values.astype(np.float64)

    # Outer split: train/test
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X, y, test_size=0.2, random_state=0)
    print(f"Abalone raw: train n={X_train_raw.shape[0]}, test n={X_test_raw.shape[0]}, d={X_train_raw.shape[1]}")

    # Inner split for hyperopt (RAW) + scalers fit ONLY on inner-train

    X_tr_raw, X_val_raw, y_tr_raw, y_val_raw = train_test_split(X_train_raw, y_train_raw, test_size=0.2, random_state=1)

    scalerX_inner = StandardScaler()
    X_tr = scalerX_inner.fit_transform(X_tr_raw)
    X_val = scalerX_inner.transform(X_val_raw)

    scalery_inner = StandardScaler()
    y_tr = scalery_inner.fit_transform(y_tr_raw.reshape(-1, 1)).reshape(-1)
    y_val = scalery_inner.transform(y_val_raw.reshape(-1, 1)).reshape(-1)

    scalerX = StandardScaler()
    X_train = scalerX.fit_transform(X_train_raw)
    X_test = scalerX.transform(X_test_raw)

    scalery = StandardScaler()
    y_train_std = scalery.fit_transform(y_train_raw.reshape(-1, 1)).reshape(-1)
    y_test_std = scalery.transform(y_test_raw.reshape(-1, 1)).reshape(-1)

    return X_train, X_test, y_train_std, y_test_std


# ---------------------------------------------------------------------------------------------------------------------
# KIN40K
# ---------------------------------------------------------------------------------------------------------------------
KIN40K_URL = "https://raw.githubusercontent.com/trungngv/fgp/master/data/kin40k/"
KIN40K_FILES = ["kin40k_train_data.asc", "kin40k_train_labels.asc", "kin40k_test_data.asc", "kin40k_test_labels.asc"]
KIN40K_DEFAULT_DIRS = ["kin40k", "Data/KIN40K/raw", "Data/KIN40K", "."]  # searched in this order


def _kin40k_dir(data_dir, download: bool):
    """
    Folder that contains the four KIN40K .asc files. Uses data_dir if given, otherwise the first of KIN40K_DEFAULT_DIRS
    that contains all four files. Downloads only if download=True and no local copy is found.
    """
    complete = lambda d: all(os.path.isfile(os.path.join(d, f)) for f in KIN40K_FILES)
    candidates = [data_dir] if data_dir is not None else KIN40K_DEFAULT_DIRS
    for d in candidates:
        if complete(d):
            return d
    if not download:
        raise FileNotFoundError(
            f"KIN40K files {KIN40K_FILES} not found in {candidates}. Put them into one of these folders, pass "
            f"prepare_kin40k(data_dir=...), or set prepare_kin40k(download=True) to download them from {KIN40K_URL}.")
    target = candidates[0]
    os.makedirs(target, exist_ok=True)
    for f in KIN40K_FILES:
        if not os.path.isfile(os.path.join(target, f)):
            print(f"Downloading {KIN40K_URL + f} ...")
            urllib.request.urlretrieve(KIN40K_URL + f, os.path.join(target, f))
    return target


def prepare_kin40k(n_train: int = 10000, data_dir: str = None, download: bool = False):
    """
    Dataset preparation for KIN40K (8 inputs, 40000 points; standard split 10000 train / 30000 test).

    :param n_train (int): number of training points (>= 10000).
    :param data_dir (str): folder with the four .asc files. If None, the folders in KIN40K_DEFAULT_DIRS are searched.
    :param download (bool): download the files if no local copy is found (default: False, use local files only).
    :return: dataset split into train and test, i.e. X_train, X_test, y_train, y_test (y in original units; it is
             standardized in core.run_full_experiment).
    """
    os.makedirs("Plots", exist_ok=True)
    os.makedirs("Data/KIN40K", exist_ok=True)
    data_dir = _kin40k_dir(data_dir, download)

    rd = lambda f: np.loadtxt(os.path.join(data_dir, f))
    X = np.vstack([rd("kin40k_train_data.asc"), rd("kin40k_test_data.asc")])
    y = np.concatenate([rd("kin40k_train_labels.asc"), rd("kin40k_test_labels.asc")])
    assert X.shape == (40000, 8) and n_train >= 10000

    X_train_raw, X_test_raw = X[:n_train], X[n_train:]
    y_train_raw, y_test_raw = y[:n_train], y[n_train:]
    print(f"KIN40K ({data_dir}): train n={X_train_raw.shape[0]}, test n={X_test_raw.shape[0]}, d={X.shape[1]}")

    scalerX = StandardScaler()
    X_train = scalerX.fit_transform(X_train_raw)
    X_test = scalerX.transform(X_test_raw)
    return X_train, X_test, y_train_raw, y_test_raw


# ---------------------------------------------------------------------------------------------------------------------
# QM9 (HOMO energy), features as in the RPCholesky experiments (github.com/eepperly/Randomly-Pivoted-Cholesky,
# experiments/qm9_krr.py): sorted Coulomb matrix padded to 29 atoms, lower triangle (435 features), HOMO in eV.
# ---------------------------------------------------------------------------------------------------------------------
QM9_URL = "https://figshare.com/ndownloader/files/3195389"  # dsgdb9nsd.xyz.tar.bz2 (QM9, 133885 xyz files)
QM9_N_MOLECULES = 133885
QM9_DEFAULT_XYZ_DIRS = ["qm9_xyz", "Data/QM9/xyz", "dsgdb9nsd.xyz"]  # extracted folders, searched in order
QM9_DEFAULT_ARCHIVES = ["dsgdb9nsd.xyz.tar.bz2", "Data/QM9/dsgdb9nsd.xyz.tar.bz2",  # archives, searched in order
                        "dsgdb9nsd_xyz_tar.bz2", "qm9.tar.bz2"]
QM9_EXTRACT_DIR = "qm9_xyz"  # where an archive is extracted to
QM9_NUCLEAR_CHARGES = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}


def qm9_coulomb_matrix(charges, coords, size):
    """
    Coulomb matrix of a molecule, padded with zeros to 'size' atoms, with rows and columns sorted by decreasing row
    norm; the lower triangle is returned as a vector. (coulomb_matrix from the RPCholesky qm9_krr.py, verbatim.)
    """
    n = len(charges)
    dists = np.linalg.norm(coords[:, np.newaxis, :] - coords[np.newaxis, :, :], axis=-1)
    np.fill_diagonal(dists, 1.0)
    M = np.outer(charges, charges) / dists
    np.fill_diagonal(M, 0.5 * charges ** 2.4)
    M_padded = np.zeros((size, size))
    M_padded[:n, :n] = M
    order = np.argsort(-np.linalg.norm(M_padded, axis=1), kind="stable")
    M_padded = M_padded[np.ix_(order, order)]
    return M_padded[np.tril_indices(size)]


def qm9_read_xyz(filename):
    """Reads one QM9 .xyz file: nuclear charges, coordinates, property line. (read_xyz from qm9_krr.py, verbatim.)"""
    with open(filename) as myfile:
        lines = myfile.readlines()
    n = int(lines[0])
    elements = []
    coords = np.zeros((n, 3))
    for i in range(n):
        fields = lines[2 + i].split()
        elements.append(fields[0])
        coords[i, :] = [float(x) for x in fields[1:4]]
    charges = np.array([QM9_NUCLEAR_CHARGES[e] for e in elements], dtype=float)
    return charges, coords, lines[1]


def _qm9_dir_complete(d: str) -> bool:
    """True if folder d contains all QM9 xyz files (dsgdb9nsd_000001.xyz ... dsgdb9nsd_133885.xyz)."""
    return (os.path.isfile(os.path.join(d, "dsgdb9nsd_000001.xyz"))
            and os.path.isfile(os.path.join(d, f"dsgdb9nsd_{QM9_N_MOLECULES:06d}.xyz")))


def _qm9_extract(archive: str, target: str) -> str:
    """Extract the QM9 archive into target and check that all files are there. The archive is never modified."""
    with open(archive, "rb") as f:
        if f.read(3) != b"BZh":
            raise RuntimeError(
                f"{archive} is not a bzip2 archive ({os.path.getsize(archive)} bytes). It is probably an "
                f"incomplete download; download dsgdb9nsd.xyz.tar.bz2 again from {QM9_URL}.")
    print(f"Extracting {archive} to {target} ...")
    os.makedirs(target, exist_ok=True)
    with tarfile.open(archive, "r:bz2") as tar:
        tar.extractall(target, filter="data")
    if not _qm9_dir_complete(target):
        raise RuntimeError(f"{target} does not contain the expected QM9 xyz files after extracting {archive}.")
    return target


def _qm9_download(archive: str):
    """
    Download the QM9 xyz archive from figshare (only used with download=True). figshare answers requests without a
    browser User-Agent with an empty response, so one is sent. Incomplete downloads are removed.
    """
    print(f"Downloading QM9 ({QM9_URL}, about 86 MB) ...")
    tmp = archive + ".part"
    req = urllib.request.Request(QM9_URL, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"})
    try:
        with urllib.request.urlopen(req, timeout=120) as response, open(tmp, "wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
        with open(tmp, "rb") as f:
            if os.path.getsize(tmp) < 80_000_000 or f.read(3) != b"BZh":
                raise RuntimeError(f"downloaded file is not the QM9 archive ({os.path.getsize(tmp)} bytes)")
        os.replace(tmp, archive)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise RuntimeError(f"Automatic download of QM9 failed ({e}). Download dsgdb9nsd.xyz.tar.bz2 in a browser from "
                           f"{QM9_URL} and pass it as prepare_qm9(archive=...).") from None


def _qm9_xyz_dir(xyz_dir, archive, download: bool) -> str:
    """
    Folder with the extracted QM9 xyz files, found in this order:
      1. xyz_dir, if given;  2. archive, if given (extracted to QM9_EXTRACT_DIR);
      3. the first complete folder in QM9_DEFAULT_XYZ_DIRS;  4. the first file in QM9_DEFAULT_ARCHIVES (extracted);
      5. only if download=True: download to dsgdb9nsd.xyz.tar.bz2 and extract.
    """
    if xyz_dir is not None:
        if not _qm9_dir_complete(xyz_dir):
            raise FileNotFoundError(f"{xyz_dir} does not contain the QM9 xyz files dsgdb9nsd_000001.xyz ... "
                                    f"dsgdb9nsd_{QM9_N_MOLECULES:06d}.xyz.")
        return xyz_dir
    if archive is not None:
        if not os.path.isfile(archive):
            raise FileNotFoundError(f"QM9 archive {archive} not found.")
        return QM9_EXTRACT_DIR if _qm9_dir_complete(QM9_EXTRACT_DIR) else _qm9_extract(archive, QM9_EXTRACT_DIR)
    for d in QM9_DEFAULT_XYZ_DIRS:
        if _qm9_dir_complete(d):
            return d
    for a in QM9_DEFAULT_ARCHIVES:
        if os.path.isfile(a):
            return _qm9_extract(a, QM9_EXTRACT_DIR)
    if not download:
        raise FileNotFoundError(
            "QM9 data not found. Searched the extracted folders " + str(QM9_DEFAULT_XYZ_DIRS) + " and the archives "
            + str(QM9_DEFAULT_ARCHIVES) + f". Download dsgdb9nsd.xyz.tar.bz2 from {QM9_URL} (figshare, "
                                          "doi:10.6084/m9.figshare.978904) and put it into the repository folder, pass prepare_qm9(archive=...) or "
                                          "prepare_qm9(xyz_dir=...), or set prepare_qm9(download=True).")
    _qm9_download(QM9_DEFAULT_ARCHIVES[0])
    return _qm9_extract(QM9_DEFAULT_ARCHIVES[0], QM9_EXTRACT_DIR)


def prepare_qm9(test_size: float = 0.2, n_total: int | None = None, seed: int = 926, xyz_dir: str = None,
                archive: str = None, download: bool = False):
    """
    Dataset preparation for QM9, target HOMO energy in eV.

    The molecules are visited in the order of a random permutation of all 133885 molecules (numpy default_rng(seed));
    files that cannot be parsed (Mathematica-style exponents such as 1.0*^-6) are skipped, as in qm9_krr.py. Of the
    first n_total parsable molecules (default: all of them), the first (1 - test_size) form the training set and the
    rest the test set. Since the molecules are in random order, this is a random split; by default the regular 80/20
    split of the whole dataset. Features: sorted Coulomb matrix (29 atoms, lower triangle, 435 features), standardized
    with training statistics.

    Examples:
        prepare_qm9()                                   all molecules, 80/20
        prepare_qm9(n_total=30000)                      random subset of 30000 molecules, 24000 / 6000
        prepare_qm9(n_total=30000, test_size=1/3)       the earlier subset split, 20000 / 10000

    The features are computed once and cached in Data/QM9; afterwards the raw data is not needed any more. The raw data
    is taken from local files: xyz_dir or archive if given, otherwise the default locations QM9_DEFAULT_XYZ_DIRS and
    QM9_DEFAULT_ARCHIVES (e.g. dsgdb9nsd.xyz.tar.bz2 in the repository folder). It is downloaded only if download=True
    and no local copy is found.

    :param test_size (float): fraction of test molecules (default: 0.2).
    :param n_total (int or None): number of molecules used (train + test); None: all parsable molecules (default).
    :param seed (int): seed of the permutation.
    :param xyz_dir (str): folder with the extracted xyz files (dsgdb9nsd_000001.xyz, ...), optional.
    :param archive (str): path of dsgdb9nsd.xyz.tar.bz2, optional (extracted to QM9_EXTRACT_DIR).
    :param download (bool): download the archive if no local copy is found (default: False).
    :return: dataset split into train and test, i.e. X_train, X_test, y_train, y_test (y = HOMO in eV; it is
             standardized in core.run_full_experiment).
    """
    assert 0.0 < test_size < 1.0, "test_size must lie in (0, 1)."
    os.makedirs("Plots", exist_ok=True)
    os.makedirs("Data/QM9", exist_ok=True)
    cache = f"Data/QM9/qm9_features_seed={seed}_n={'all' if n_total is None else n_total}.npz"

    if os.path.exists(cache):
        data = np.load(cache)
        X, y = data["X"], data["y"]
        print(f"QM9: features loaded from {cache}")
    else:
        xyz_dir = _qm9_xyz_dir(xyz_dir, archive, download)
        order = np.random.default_rng(seed).permutation(QM9_N_MOLECULES)
        X, y, skipped = [], [], 0
        for i in order:
            try:
                charges, coords, props = qm9_read_xyz(os.path.join(xyz_dir, f"dsgdb9nsd_{i + 1:06d}.xyz"))
                y_i = float(props.split()[7]) * 27.2114  # HOMO, Hartree -> eV
            except (ValueError, KeyError):
                skipped += 1
                continue
            X.append(qm9_coulomb_matrix(charges, coords, 29))
            y.append(y_i)
            if n_total is not None and len(y) == n_total:
                break
        X, y = np.array(X), np.array(y)
        np.savez(cache, X=X, y=y)
        print(f"QM9 ({xyz_dir}): {skipped} unparsable files skipped; wrote {cache}")

    # molecules are in random order: first (1 - test_size) train, rest test
    n_test = int(round(test_size * len(y)))
    n_train = len(y) - n_test
    X_train_raw, X_test_raw = X[:n_train], X[n_train:]
    y_train_raw, y_test_raw = y[:n_train], y[n_train:]
    print(f"QM9: train n={X_train_raw.shape[0]}, test n={X_test_raw.shape[0]}, d={X.shape[1]}")

    scalerX = StandardScaler()
    X_train = np.nan_to_num(scalerX.fit_transform(X_train_raw))
    X_test = np.nan_to_num(scalerX.transform(X_test_raw))
    return X_train, X_test, y_train_raw, y_test_raw