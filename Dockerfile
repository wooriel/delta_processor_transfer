FROM tensorflow/tensorflow:1.3.0-gpu

# Create a normal user named "user"
ARG USERNAME=user
ARG USER_UID=1000
ARG USER_GID=1000

RUN groupadd --gid ${USER_GID} ${USERNAME} && \
    useradd --uid ${USER_UID} --gid ${USER_GID} -m ${USERNAME}

# Python 2.7-compatible pip / package versions
RUN pip install --upgrade "pip<21" "setuptools<45" "wheel<0.35" && \
    pip install numpy==1.13.3 h5py==2.7.1

# Create working directory
RUN mkdir -p /home/${USERNAME}/delta_processor_transfer && \
    chown -R ${USERNAME}:${USERNAME} /home/${USERNAME}

USER ${USERNAME}
WORKDIR /home/${USERNAME}/delta_processor_transfer

CMD ["/bin/bash"]