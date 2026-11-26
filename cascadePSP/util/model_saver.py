import os
import torch

class ModelSaver:
    def __init__(self, id, run_root=None):

        if id is None:
            self.no_log = True
            print('Saving has been disbaled.')
        else:
            self.no_log = False
            if run_root is None:
                self.save_path = os.path.join('.', 'weights', '%s' % id)
            else:
                self.save_path = os.path.join(run_root, id, 'weights')

    def save_model(self, model, step):
        if self.no_log:
            print('Saving has been disabled.')
            return

        os.makedirs(self.save_path, exist_ok=True)

        model_path = os.path.join(self.save_path, 'model_%s' % step)
        torch.save(model.state_dict(), model_path)
        print('Model saved to %s.' % model_path)
