#!/usr/bin/env python
"""fringe.py"""
from astropy.io import fits
import numpy as np
import sys
import os
import glob
from fringez.utils import create_fits
from fringez.utils import flatten_images


def generate_fringe_map(image, mask_image=None):
    """
    Create a fringe map from a science image.
    If a mask is provided, it is used to zeroed out outlier pixels.
    Else, pixels +-5 sigma are zeroed out.
    """
    fringe_map = np.zeros_like(image)
    fringe_map[:] = image[:]

    median = np.median(image)
    median_absdev = np.median(np.abs(image - median))

    if mask_image is None:
        pixel_5sigma_plus  = median + (median_absdev * 1.48 * 5)
        pixel_5sigma_minus = median - (median_absdev * 1.48 * 5)

        cond1 = fringe_map >= pixel_5sigma_plus
        cond2 = fringe_map <= pixel_5sigma_minus

        mask = cond1 + cond2

        fringe_map[mask] = median
    else:
        mask = mask_image != 0
        fringe_map[mask] = median

    fringe_map -= median
    fringe_map /= median_absdev

    return fringe_map, median_absdev


def gather_flat_fringe_maps(N_samples, parallelFlag):
    """
    Gathers all of the fringe images in the directory,
    flattened for 1D analysis.
    """
    filename_arr, fringes = gather_fringe_maps(N_samples, parallelFlag)
    fringe_maps_flattened, image_shape = flatten_images(fringes)

    return filename_arr, fringe_maps_flattened, image_shape


def gather_fringe_maps(N_samples, parallelFlag=False):
    """
    Gathering all fringed images in the directory, as 2D arrays.
    """
    if parallelFlag:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
    else:
        rank, size = 0, 1

    if rank == 0:
        # Only select images currently on disk
        fringe_filename_list = glob.glob('*.fts')
        fringe_filename_list.sort()
        fringe_filename_list = np.array(fringe_filename_list)

        N_images = len(fringe_filename_list)

        # Calculate the size of the samples
        if N_samples is None:
            N_samples = N_images

        N_images_per_sample = int(N_images / N_samples)
        print(f'{int(N_images)} image on disk | {int(N_samples)} samples -> ~{int(N_images_per_sample)} images per sample')

        fringe_maps = []
    else:
        fringe_filename_list = None
        fringe_maps = None

    if parallelFlag:
        fringe_filename_list = comm.bcast(fringe_filename_list, root=0)
        image_shape = (2048, 2048)
        N_images = len(fringe_filename_list)

    for id_sample in range(N_samples):
        if rank == 0 and id_sample % 10 == 0:
            print('Generating fringe sample %i/%i' % (id_sample, N_samples))

        idx_sample = np.arange(id_sample, N_images, N_samples).astype(int)
        my_idx_sample = np.array_split(idx_sample, size)[rank]

        image_shape = (2048, 2048)
        my_sample = np.zeros((len(my_idx_sample), image_shape[0], image_shape[1]))

        for i, idx in enumerate(my_idx_sample):
            fringe_filename = fringe_filename_list[idx]

            with fits.open(fringe_filename) as f:
                data_fringe = f[0].data
            
            if data_fringe.shape != image_shape:
                print(
                    f'{str(fringe_map.shape)} != {str(image_shape)}\n'
                    f'** ALL FRINGE MAPS MUST BE THE SAME SIZE **\n'
                    f'** EXITING **'
                )
                sys.exit(0)

            fringe_map, _ = generate_fringe_map(data_fringe, mask_image=None)
            my_sample[i] = fringe_map

            del data_fringe, fringe_map

        if parallelFlag:
            sizes = [
                len(a) * image_shape[0] * image_shape[1]
                for a in np.array_split(idx_sample, size)
            ]
            displacements_input = np.insert(np.cumsum(sizes), 0, 0)[0:-1]

            if rank == 0:
                sample = np.zeros((len(idx_sample), image_shape[0], image_shape[1]))
            else:
                sample = None

            comm.Gatherv(my_sample, [sample, sizes, displacements_input, MPI.DOUBLE], root=0)
        else:
            sample = my_sample

        if rank == 0:
            sample_median = np.median(sample, axis=0)
            fringe_maps.append(sample_median)

    return fringe_filename_list, fringe_maps 


def append_eigenvalues_to_header(header, fringe_ica):
    for i, eigenvalue in enumerate(fringe_ica.T):
        header['PCAEIG%02d' % i] = eigenvalue[0]

    return header


def calculate_fringe_bias(fringe_map, median_absdev, fringe_model):
    """
    Generates fringe bias image for the provided science image.
    These formulas are taken from the scikit-learn estimator's
    transform and inverse transform methods.

    Models are loaded from disk as
    fringe_{MODEL_NAME}_comp{N_COMPONENTS}.c{CID}_q{QID}.{DATE}.model
    """

    fringe_map = fringe_map.flatten()
    fringe_map_transposed = fringe_map.reshape(1, len(fringe_map))

    mean = fringe_model['mean']
    components = fringe_model['components']
    explained_variance = fringe_model['explained_variance']

    fringe_map_centered = fringe_map_transposed - mean
    fringe_proj = np.dot(fringe_map_centered, components.T)
    fringe_proj /= np.sqrt(explained_variance)

    fringe_bias = np.dot(fringe_proj, np.sqrt(explained_variance[:, np.newaxis]) * components) + mean
    fringe_bias *= median_absdev
    fringe_bias = fringe_bias.astype(fringe_map.dtype)

    return fringe_bias, fringe_proj


def remove_fringe(
    image_name,
    fringe_model_name,
    debugFlag=False
):
    """
    Subtracts the fringe bias image from the science image, resulting in
    a clean image with extension *sciimg.clean.fits.

    Models are loaded from disk as
    fringe_{MODEL_NAME}_comp{N_COMPONENTS}.c{CID}_q{QID}.{DATE}.model
    """

    if not os.path.exists(image_name):
        print('Image missing! Exiting...')
        sys.exit(0)

    if not os.path.exists(fringe_model_name):
        print('Fringe model missing! Exiting...')
        sys.exit(0)

    print(f'Generating clean image for {image_name}')

    with fits.open(image_name) as f:
        image = f[0].data
        header = f[0].header

    fringe_map, median_absdev = generate_fringe_map(image)

    fringe_model = np.load(fringe_model_name)

    fringe_bias, fringe_proj = calculate_fringe_bias(fringe_map, median_absdev, fringe_model)
    fringe_bias = fringe_bias.reshape(image.shape)

    header = append_eigenvalues_to_header(header, fringe_proj)
    header['FRNGMDL'] = os.path.basename(fringe_model_name)

    image_clean = image - fringe_bias
    image_clean_fname = image_name.replace('.fts', '_clean.fts')
    create_fits(image_clean_fname, image_clean, header)
    print(f'-- {image_clean_fname} saved to disk')

    if debugFlag:
        extension = os.path.basename(fringe_model_name).replace('.model',
                                                                '.bias')
        fname = image_name.replace('.fits', f'.{extension}.fits')
        create_fits(fname, fringe_bias, header)

        print(f'-- {fname} saved to disk')
