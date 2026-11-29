#![forbid(unsafe_code)]
#![allow(clippy::duplicate_mod, clippy::module_inception)]

#[allow(unused_imports)]
use invar::{
    array_limits, budget, check, front, general_net, hex, layout_contract, mir, numeric_contract,
    tensor_cache,
};

#[path = "gnet05_corpus/main.rs"]
mod gnet05_corpus;
#[path = "gnet_compiled/main.rs"]
mod gnet_compiled;
#[path = "gnet_device_model/main.rs"]
mod gnet_device_model;
#[path = "gnet_net/main.rs"]
mod gnet_net;
#[path = "gnet_numeric_host/main.rs"]
mod gnet_numeric_host;
#[path = "gnet_provenance/main.rs"]
mod gnet_provenance;
#[path = "gnet_slices/main.rs"]
mod gnet_slices;
#[path = "normal_form/main.rs"]
mod normal_form;
