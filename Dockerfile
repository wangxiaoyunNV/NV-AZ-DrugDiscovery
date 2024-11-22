FROM nvcr.io/nvidian/cvai_bnmo_trng/bionemo:targetdiff_fw_test

WORKDIR /targetdiff

# COPY ./local-directory /targetdiff/

RUN pip install func_timeout plotly

# CMD

# ENV

# EXPOSE

