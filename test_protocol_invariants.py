from pathlib import Path


ROOT = Path(__file__).resolve().parent


def source(name):
    return (ROOT / name).read_text()


def test_main_protocol_budget():
    text = source("run_experiments.py")
    assert "N_TRIALS = 10" in text
    assert "N_EPOCHS = 200" in text


def test_efficiency_selects_epoch_on_validation():
    text = source("run_data_efficiency.py")
    assert "np.argmax(validation_auc_history)" in text
    assert "VAL_SIZE = 300" in text


def test_train_only_median_is_used():
    main_text = source("run_experiments.py")
    efficiency_text = source("run_data_efficiency.py")

    assert "target_values[train_indices]" in main_text
    assert "values[train_pool]" in efficiency_text


def test_default_configuration():
    text = source("config.py")
    assert "N_MAX = 9" in text
    assert 'ATOM_TYPES = ["C", "N", "O", "F"]' in text
    assert "N_LAYERS = 1" in text

