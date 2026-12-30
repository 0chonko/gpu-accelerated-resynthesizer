# The CUDA engine, built with -Dsynth-cuda=true.  Sources shared with the command line tool in gpu/.
if not get_option('synth-use-glib')
  error('synth-cuda needs synth-use-glib')
endif
add_languages('cpp', native: false)
add_languages('cpp', native: true)
add_languages('cuda', native: false)

# the jump table of the random number generator, compiled into the library
mtjump_gen = executable('mtjump_gen', 'rng/mtjump_gen.cpp', native: true, override_options: ['cpp_std=c++17'])
mtjump_bin = custom_target('mtjump.bin', output: 'mtjump.bin', command: [mtjump_gen, '@OUTPUT@'])
mtjump_header = custom_target('mtjump_table.h',
  input: mtjump_bin,
  output: 'mtjump_table.h',
  command: [find_program('python3'), files('embed.py'), '@INPUT@', '@OUTPUT@'])

cuda_args = ['-DUSE_CUDA', '-DJUMP_TABLE_EMBEDDED', '-arch=' + get_option('synth-cuda-arch')]
if host_machine.cpu_family() == 'x86_64'
  cuda_args += ['-Xcompiler', '-mavx2']
endif

cuda_libs += static_library('resynthesizer-cuda',
  ['engine_cuda.cu', mtjump_header],
  include_directories: include_directories('.', 'host'),
  cuda_args: cuda_args,
  dependencies: [dependency('cuda', modules: []), dependency('threads')],
  override_options: ['cuda_std=c++17'],
  install: false,
)
