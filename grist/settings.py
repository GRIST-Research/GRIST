"""Settings of the evaluated models. They define architectures and gates; they contain no trained weights."""
URBAN_GATE_500 = dict(tau=0.08045527516891167, q0=0.007886712838851265, Va=3.0373416793495536, Vv=48.417152104538154, mu_v=5.790453783677004,
                      var_v=14.887797083638828, tau_ls=0.1777476333799856, q0_ls=0.005090766837421005, tau_lin3=0.860824910683237, q0_lin3=0.0206322019556963)
URBAN_BACKBONE = dict(D=192, L_enc=3, M_sub=8, L_ref=2, n_subheads=8, heads=8, drop=0.12, drop_path=0.22, prob_loss="boltzmann")
URBAN_DENOISER = dict(D=192, L_enc=4, heads=8, drop=0.10)
URBAN_ADAPTERS = dict(D=192, heads=8, drop=0.14)
HIGHWAY_GATE = dict(tau=0.004934061369192589, q0=0.000864089669066148)
HIGHWAY_MIXED = dict(D=192, L_enc=4, M=8, n_subheads=5, heads=8, drop=0.07, drop_path=0.14, use_loc=1)
# The two transfer directions share their dimensions and use no absolute road position. They differ only in dropout and drop path,
# which act during training and change neither the number of parameters nor a forward pass in evaluation mode.
HIGHWAY_TRANSFER_I80_TO_US101 = dict(D=192, L_enc=4, M=8, n_subheads=5, heads=8, drop=0.08, drop_path=0.15, use_loc=0)
HIGHWAY_TRANSFER_US101_TO_I80 = dict(D=192, L_enc=4, M=8, n_subheads=5, heads=8, drop=0.09, drop_path=0.16, use_loc=0)
HIGHWAY_TRANSFER = HIGHWAY_TRANSFER_I80_TO_US101  # earlier name, kept for compatibility
PARAMETERS = dict(urban_backbone=29667491, urban_denoiser=2290799, urban_full=36085546, highway_mixed=32263209, highway_transfer=32173993)
