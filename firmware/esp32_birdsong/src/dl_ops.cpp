// Registers only the ESP-DL operators the bird model uses (as esp32-diffusion's app does).
// ESP-DL's own ModuleCreator::register_dl_modules() registers all of them, which links in
// about 60 operators and their kernels. It is a weak symbol in the prebuilt library, so this
// strong definition replaces it and the linker drops the operators nothing uses.
// If the model gains an operator, add it here: dl::Model fails to load an unknown one.
#define register_dl_modules register_dl_modules_all
#include "dl_module_creator.hpp"
#undef register_dl_modules

using namespace dl::module;

void register_used_modules(ModuleCreator *self) asm("_ZN2dl6module13ModuleCreator19register_dl_modulesEv");

void register_used_modules(ModuleCreator *self) {
  static bool done = false;
  if (done) return;
  done = true;
  self->register_module("Conv", Conv::deserialize);
  self->register_module("Relu", Relu::deserialize);
  self->register_module("GlobalAveragePool", GlobalAveragePool::deserialize);
}
