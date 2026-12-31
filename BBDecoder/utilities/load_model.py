

def load_matching_weights(model, pretrained_dict):
    '''
    Loads the pretrained weights whose name and shape match the model.

    model: The model to load the weights on to.
    pretrained_dict: State Dict of the pretrained model. Checkpoints saved from a model
        wrapped by an earlier version of BBDecoder, with 'main_layer' in the names, work too.
    '''
    model_dict = model.state_dict()
    pretrained_dict = {k if k in model_dict else k.replace('.main_layer.', '.', 1): v
                       for k, v in pretrained_dict.items()}

    # Filter out unnecessary keys
    matching = {k: v for k, v in pretrained_dict.items()
                if k in model_dict and model_dict[k].shape == v.shape}

    print('usage percentage: ', (len(matching)*100)/max(len(pretrained_dict), 1))
    model_dict.update(matching)
    model.load_state_dict(model_dict)

    return model
