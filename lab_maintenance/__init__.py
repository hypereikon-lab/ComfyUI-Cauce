import json
from pathlib import Path
from threading import Lock

from .store import inventory, purge

_lock = Lock()


class OutputInventory:
    CATEGORY = 'CAUCE/Persistence'
    RETURN_TYPES = ('STRING',)
    FUNCTION = 'execute'
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float('nan')

    def execute(self):
        import folder_paths
        with _lock:
            report = inventory(folder_paths.get_output_directory())[2]
        text = json.dumps(report, ensure_ascii=False)
        return {'ui': {'text': [text]}, 'result': (text,)}


class OutputPurge(OutputInventory):
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'snapshot': ('STRING', {'default': ''})}}

    def execute(self, snapshot):
        import folder_paths
        # This value is delivered through the installation, never through the graph.
        with _lock:
            permit = Path(__file__).with_name('approved-snapshot.txt').read_text().strip()
            report = purge(folder_paths.get_output_directory(), snapshot, permit)
        text = json.dumps(report, ensure_ascii=False)
        return {'ui': {'text': [text]}, 'result': (text,)}


NODE_CLASS_MAPPINGS = {'CauceInsideOutputInventory': OutputInventory, 'CauceInsideOutputPurge': OutputPurge}

NODE_DISPLAY_NAME_MAPPINGS = {'CauceInsideOutputInventory': 'Inventory Inside Valdivia Outputs',
                              'CauceInsideOutputPurge': 'Retire Approved Inside Valdivia Outputs'}
