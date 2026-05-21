#!/usr/bin/env python
"""model.py"""
import numpy as np
from sklearn import decomposition
from time import time
from datetime import datetime
import shutil
from fringez.plot import plot_gallery


def return_estimators(n_components):
    """Returns all of the estimators that can be used to generate models.
    A larger selection of possible estimators have been commented out, but
    could be uncommented."""

    estimators = [(
        'PCArandom',
        decomposition.PCA(
            n_components=n_components,
            svd_solver='randomized',
            whiten=True
        )
    )]

    # estimators = [(
    #     'PCArandom',
    #     decomposition.PCA(
    #         n_components=n_components,
    #         svd_solver='randomized',
    #         whiten=True
    #     )
    # ),(
    #     'PCAfull',
    #     decomposition.PCA(
    #         n_components=n_components,
    #         svd_solver='full',
    #         whiten=True
    #     )
    # ),(
    #     'PCAarpack',
    #     decomposition.PCA(
    #         n_components=n_components,
    #         svd_solver='arpack',
    #         whiten=True
    #     )
    # ),(
    #     'PCAauto',
    #     decomposition.PCA(
    #         n_components=n_components,
    #         svd_solver='auto',
    #         whiten=True
    #     )
    # )]

    return estimators


def return_estimator_names():
    """Returns the names of all of the estimators being currently used."""

    estimators = return_estimators(1)
    estimator_names = [e[0] for e in estimators]

    return estimator_names


def generate_models(
    filename_arr,
    fringe_maps_flattened,
    image_shape,
    fringe_model_name=None,
    n_components=10,
    plotFlag=False
):
    """Generates fringe models by applying an estimator method to a collection
    of fringe maps.

    Models are saved to disk as
    fringe_{MODEL_NAME}_comp{N_COMPONENTS}.c{CID}_q{QID}.{DATE}.model
    """

    estimators = return_estimators(n_components=n_components)

    for name, estimator in estimators:
        timestamp = datetime.now().strftime('%Y%m%d')

        if fringe_model_name is None:
            model_name = f'fringe_{name}_comp{n_components:02d}_{timestamp}'
        else:
            model_name = f'fringe_{name}_comp{n_components:02d}_{fringe_model_name}_{timestamp}'
        
        print(f"Extracting the top {n_components} components in {name}")

        t0 = time()
        estimator.fit(fringe_maps_flattened)  # subtracts mean and whitens

        train_time = (time() - t0)
        print(f"Fitting Model: done in {train_time:0.3f}s")

        np.savez(
            model_name,
            mean=estimator.mean_,
            components=estimator.components_,
            explained_variance=estimator.explained_variance_
        )
        
        shutil.move(f'{model_name}.npz', f'{model_name}.model')
        print(f"Fringe Model saved as: {model_name}.model")

        log_name = f'{model_name}.model_list'
        
        with open(log_name, 'w') as f:
            for fname in filename_arr:
                f.write(f"{fname}\n")
        
        print(f"Log saved as: {log_name}")

        if plotFlag:
            title = f"{model_name} components"
            
            plot_gallery(
                title,
                estimator.components_[:n_components],
                image_shape
            )
