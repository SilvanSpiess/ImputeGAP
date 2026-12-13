config_dict_sadi = {
    'train': {
        'epochs': 5000,     # Reduce to 1000 or less if training takes too long
        'batch_size': 16,
        'lr': 1.0e-4        # Increase to 1.0e-3 if training takes too long
    },      
    'diffusion': {
        'layers': 4,        # Reduce to 2 if training takes too long
        'channels': 64,
        'nheads': 8,
        'diffusion_embedding_dim': 128,
        'beta_start': 0.0001,
        'beta_end':  0.5,
        'num_steps': 50,
        'schedule': "cosine",
        'is_fast': False,
    },
    'model': {
        'is_unconditional': 0,
        'timeemb': 128,
        'featureemb': 16,
        'target_strategy': "mix", # noise mix
        'type': 'SAITS',
        'n_layers': 4,
        'loss_weight_p': 1,
        'loss_weight_f': 1,
        'd_time': 50,
        #'n_feature': n_features, #len(given_features),
        'd_model':  256,    # temps=1024, reduce to 64 if trainng takes too long
        'd_inner': 128,     # temps=512,
        'n_head': 8,        # Reduce to 4 if training takes too long
        'd_k': 64,          #len(given_features), reduce to 16 if trainng takes too long
        'd_v': 64,          #len(given_features), reduce to 16 if trainng takes too long
        'dropout': 0.1,
        'diagonal_attention_mask': False,
    },
    'ablation': {
        'fde-choice': 'fde-conv-multi',
        'fde-layers': 4,
        'is_fde': True,
        'weight_combine': True,
        'no-mask': False,
        'fde-diagonal': True,
        'is_fde_2nd': False,
        'reduce-type': 'linear',
        'is_2nd_block': True
    }
}