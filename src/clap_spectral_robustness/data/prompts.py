"""Official ESC-50 target order; keep prompts fixed across all conditions.

Source: https://github.com/karolpiczak/ESC-50/blob/master/meta/esc50.csv
"""

ESC50_CLASSES = [
    'dog', 'rooster', 'pig', 'cow', 'frog', 'cat', 'hen', 'insects', 'sheep', 'crow',
    'rain', 'sea_waves', 'crackling_fire', 'crickets', 'chirping_birds',
    'water_drops', 'wind', 'pouring_water', 'toilet_flush', 'thunderstorm',
    'crying_baby', 'sneezing', 'clapping', 'breathing', 'coughing', 'footsteps',
    'laughing', 'brushing_teeth', 'snoring', 'drinking_sipping',
    'door_wood_knock', 'mouse_click', 'keyboard_typing', 'door_wood_creaks',
    'can_opening', 'washing_machine', 'vacuum_cleaner', 'clock_alarm',
    'clock_tick', 'glass_breaking', 'helicopter', 'chainsaw', 'siren', 'car_horn',
    'engine', 'train', 'church_bells', 'airplane', 'fireworks', 'hand_saw',
]
TAXONOMY = dict(zip(
    ['Animals', 'Nature', 'Human', 'Domestic', 'Urban'],
    [ESC50_CLASSES[i:i + 10] for i in range(0, 50, 10)],
))
CLASS_TO_CATEGORY = {name: group for group, names in TAXONOMY.items() for name in names}


def clean_label(label):
    return label.replace('_', ' ')


def get_prompts_for_classes(classes, template='this is the sound of {}'):
    return [template.format(clean_label(name)) for name in classes]
