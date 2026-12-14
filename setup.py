from setuptools import setup, find_packages

setup(
    name="hgatformer",
    version="1.0.0",
    packages=find_packages(exclude=["tests", "scripts"]),
    python_requires=">=3.9,<3.12",
    install_requires=[
        "tensorflow>=2.10,<2.16",
        "numpy<2",
        "scipy",
        "opencv-python",
        "h5py",
        "huggingface_hub",
    ],
    author="Shahin Alom",
    author_email="malom1@aggies.ncat.edu, skgaire@ncat.edu, ashahin200@gmail.com",
    description="HGAT-Former: a hybrid CNN-Transformer for nuclei segmentation in label-free csPWS microscopy.",
    url="https://github.com/<your-github-username>/HGAT-Former",
    license="MIT",
    include_package_data=True,
)
