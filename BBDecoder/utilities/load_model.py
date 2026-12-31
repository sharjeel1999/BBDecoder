

def load_matching_weights(model, pretrained_dict):
    '''
    Loads the pretrained weights whose name and shape match the model.

    model: The model to load the weights on to.
    pretrained_dict: State Dict of the pretrained model.
    '''
    model_dict = model.state_dict()

    # Filter out unnecessary keys
    matching = {k: v for k, v in pretrained_dict.items()
                if k in model_dict and model_dict[k].shape == v.shape}

    print('usage percentage: ', (len(matching)*100)/max(len(pretrained_dict), 1))
    model_dict.update(matching)
    model.load_state_dict(model_dict)

    return model
