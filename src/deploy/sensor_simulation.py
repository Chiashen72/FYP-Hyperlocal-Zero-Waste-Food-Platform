import random
import time

class GasSensor:
    def get_reading(self):
        # Simulates MQ-135 reading (0-5V)
        # > 3.2V means food is spoiling (Methane/Ammonia)
        time.sleep(0.05) 
        return random.uniform(0.5, 4.0)

def fuse_data(visual_class, visual_conf, gas_voltage):
    GAS_THRESHOLD = 3.2
    final_class = visual_class
    note = "Visual Only"
    
    if gas_voltage > GAS_THRESHOLD:
        if visual_class == "Fresh":
            final_class = "Rotten"
            note = "GAS OVERRIDE (Spoilage Detected)"
        else:
            note = "Multimodal Confirmation"
    
    return final_class, note
