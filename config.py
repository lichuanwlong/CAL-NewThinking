# Recommendation:
# If you are working with multiple machines, it is advisable to create separate configuration files, e.g., config_machine1.py, ..., config_machinen.py.
# Then, use different scripts to load machine-specific settings, for example:
# CONFIG_VALUES=$(python -c "from config_machine1 import dataset_root, predictor_path")

dataset_root = "/home/lichuanlong/OWDFA-CAL/data"
predictor_path = "/home/lichuanlong/OWDFA-CAL/data/shape_predictor_68_face_landmarks.dat"