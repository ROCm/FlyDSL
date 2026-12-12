# Directory scope so the definition also reaches obj.MLIRFlyToROCDL, which is
# where add_mlir_conversion_library actually compiles the sources.
if(LLD_FOUND)
  add_compile_definitions(FLYDSL_HAS_LLD_LIBRARY)
endif()

add_mlir_conversion_library(MLIRFlyToROCDL
  FastMathOps.cpp
  FloatConversions.cpp
  FlyToROCDL.cpp
  FlyEmitGPUBinary.cpp
  KtraceToROCDL.cpp

  DEPENDS
  MLIRFlyIncGen
  MLIRFlyROCDLIncGen
  MLIRKtraceIncGen
  FlyToROCDLPassIncGen

  LINK_LIBS PUBLIC
  MLIRFlyDialect
  MLIRFlyROCDLDialect
  MLIRKtraceDialect

  MLIRAMDGPUUtils
  MLIRArithDialect
  MLIRControlFlowTransforms
  MLIRFuncTransforms
  MLIRGPUDialect
  MLIRGPUTransforms
  MLIRIR
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRMathDialect
  MLIRMathToROCDL
  MLIRPass
  MLIRROCDLDialect
  MLIRROCDLTarget
  MLIRSCFDialect
  MLIRSCFTransforms
  MLIRTransforms
  MLIRUBDialect
  MLIRVectorDialect
)

if(LLD_FOUND)
  target_link_libraries(MLIRFlyToROCDL PUBLIC lldCommon lldELF)
endif()
