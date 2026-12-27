project('p2_nixl_harness', 'cpp',
  version: '0.1.0',
  default_options: ['cpp_std=c++20', 'optimization=3']
)

nixl_dep = dependency('nixl', required: true)
threads_dep = dependency('threads')

executable('slab_bench',
  'slab_bench.cpp',
  dependencies: [nixl_dep, threads_dep],
  install: false
)

executable('repost_torture',
  'repost_torture.cpp',
  dependencies: [nixl_dep, threads_dep],
  install: false
)
