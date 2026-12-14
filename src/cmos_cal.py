"""
===============================================================================
FILE        : cmos_cal.py
AUTHOR      : Neil Ghugare
PROJECT     : CMOS Calibration
CREATED     : 2026-12-13
UPDATED     : 2026-12-13

DESCRIPTION :
    CMOS calibration files for master biases, darks, flats, and calibrated
    science images. 

CHANGELOG   :
    - 2026-12-13 (v1.0): Initial release.
===============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import glob

from astropy.io import fits
from astropy.visualization import ImageNormalize, ZScaleInterval
from pathlib import Path
from tqdm import tqdm

def master_bias(fp: str, save_img: bool = False) -> np.array:
    """
    Creates the master bias read noise array.
    
    Parameters (Required):
    ----------------------
    fp : str
        The glob filepath/directory where the biases are.
    
    Parameters (Optional):
    ----------------------
    save_img : bool (False)
        Whether the master bias file image should be created and saved.
    
    Returns:
    --------
    np.array
        The master bias array.
    """
    
    bias_stack = np.array([fits.getdata(f) for f in glob.glob(fp)])
    master = np.median(bias_stack, axis=0)

    if save_img:
        plt.imshow(master, norm=ImageNormalize(master, interval=ZScaleInterval()))
        cbar = plt.colorbar()
        cbar.set_label('Z-Scale Interval')
        plt.xlabel(r'$x$')
        plt.ylabel(r'$y$')
        plt.title('Master Bias with Z-Scale Normalization')
        plt.savefig('master_bias.png', dpi=300)
        plt.close()

    return master

def master_dark(fp: str, master_bias: np.array, save_img: bool = False) -> np.array:
    """
    Creates the master dark dark current array.
    
    Parameters (Required):
    ----------------------
    fp : str
        The glob filepath/directory where the darks are.
    master_bias : np.array
        The master bias array. 
    
    Parameters (Optional):
    ----------------------
    save_img : bool (False)
        Whether the master dark file image should be created and saved.
    
    Returns:
    --------
    np.array
        The master dark array.
    """

    dark_stack = np.array([fits.getdata(f) - master_bias for f in glob.glob(fp)])
    master = np.median(dark_stack, axis=0)

    if save_img:
        plt.imshow(master, norm=ImageNormalize(master, interval=ZScaleInterval()))
        cbar = plt.colorbar()
        cbar.set_label('Z-Scale Interval')
        plt.xlabel(r'$x$')
        plt.ylabel(r'$y$')
        plt.title('Master Dark with Z-Scale Normalization')
        plt.savefig('master_dark.png', dpi=300)
        plt.close()

    return master

def master_flat(fp: str, master_bias: np.array, master_dark: np.array, tF: float, tD: float, save_img: bool = False) -> np.array:
    """
    Creates the master flat-field array.
    
    Parameters (Required):
    ----------------------
    fp : str
        The glob filepath/directory where the flats are.
    master_bias : np.array
        The master bias array.
    master_dark : np.array
        The master dark array.
    tF : float
        The flat-field exposure time for corrections.
    tD : float
        The dark exposure time for corrections.
    
    Parameters (Optional):
    ----------------------
    save_img : bool (False)
        Whether the master flat file image should be created and saved.
    
    Returns:
    --------
    np.array
        The master flat array.
    """

    norm_flats = []
    for f in glob.glob(fp):
        data = fits.getdata(f)

        f_corr = (data - master_bias) - (tF/tD)*master_dark
        f_norm = f_corr / np.median(f_corr)
        norm_flats.append(f_norm)

    master = np.median(np.array(norm_flats), axis=0)
    master /= np.median(master)

    if save_img:
        plt.imshow(master, norm=ImageNormalize(master, interval=ZScaleInterval()))
        cbar = plt.colorbar()
        cbar.set_label('Z-Scale Interval')
        plt.xlabel(r'$x$')
        plt.ylabel(r'$y$')
        plt.title('Master Flat with Z-Scale Normalization')
        plt.savefig('master_flat.png', dpi=300)
        plt.close()

    return master

def calibrate_science_image(fp: str, master_bias: np.array, master_dark: np.array, master_flat: np.array,
                            tO: float, tD: float, out_file: str, overwrite: bool = True) -> None:
    """
    Calibrates a singular science image with bias/flat/dark corrections.
    
    Parameters (Required):
    ----------------------
    fp : str
        The glob filepath/directory where the science image is.
    master_bias : np.array
        The master bias array.
    master_dark : np.array
        The master dark array.
    master_flat : np.array
        The master flat array.
    tO : float
        The object exposure time for corrections.
    tD : float
        The dark exposure time for corrections.
    out_file : str
        The output file name and extension after calibration.
    
    Parameters (Optional):
    ----------------------
    overwrite : bool (True)
        Whether an existing file should be overwritten.
    
    Returns:
    --------
    None
        
    """
    
    data, header = fits.getdata(fp, header=True)

    cal = data - master_bias - (tO/tD)*master_dark
    cal /= master_flat
    cal *= np.mean(master_flat)

    fits.writeto(out_file, cal.astype(np.float32), header=header, overwrite=overwrite)

