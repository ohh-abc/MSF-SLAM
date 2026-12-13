#include "Thirdparty/g2o/g2o/core/block_solver.h"
#include "Thirdparty/g2o/g2o/core/optimization_algorithm_levenberg.h"
#include "Thirdparty/g2o/g2o/core/sparse_optimizer.h"
#include "Thirdparty/g2o/g2o/solvers/linear_solver_dense.h"
#include "Thirdparty/g2o/g2o/types/types_six_dof_expmap.h"

#include <cmath>
#include <iostream>

// Exercise library constructors and optimizer calls with caller-side Eigen
// objects. Linking a stale g2o built with a different Eigen ABI crashes here.
int main()
{
    g2o::SparseOptimizer optimizer;
    auto* linear = new g2o::LinearSolverDense<g2o::BlockSolver_6_3::PoseMatrixType>();
    optimizer.setAlgorithm(new g2o::OptimizationAlgorithmLevenberg(
        new g2o::BlockSolver_6_3(linear)));

    auto* pose = new g2o::VertexSE3Expmap();
    pose->setId(0);
    const g2o::SE3Quat initial(Eigen::Quaterniond::Identity(), Eigen::Vector3d(0.1, -0.1, 0.2));
    pose->setEstimate(initial);
    optimizer.addVertex(pose);
    g2o::SparseOptimizer::VertexContainer vertices{pose};
    optimizer.push(vertices);
    pose->setEstimate(g2o::SE3Quat());
    optimizer.pop(vertices);
    if ((pose->estimate().translation() - initial.translation()).norm() > 1e-12) {
        std::cerr << "g2o pose backup restored an incorrect estimate: "
                  << pose->estimate().translation().transpose() << '\n';
        return 1;
    }

    for (int i = 0; i < 30; ++i) {
        auto* edge = new g2o::EdgeStereoSE3ProjectXYZOnlyPose();
        edge->setVertex(0, pose);
        edge->fx = 535.4;
        edge->fy = 539.2;
        edge->cx = 320.1;
        edge->cy = 247.6;
        edge->bf = 40.0;
        edge->Xw = Eigen::Vector3d((i % 6 - 2.5) * 0.3,
                                   (i / 6 - 2.0) * 0.3, 2.0 + (i % 4) * 0.4);
        const auto& p = edge->Xw;
        const double u = edge->fx * p.x() / p.z() + edge->cx;
        edge->setMeasurement(Eigen::Vector3d(u, edge->fy * p.y() / p.z() + edge->cy,
                                             u - edge->bf / p.z()));
        edge->setInformation(Eigen::Matrix3d::Identity());
        optimizer.addEdge(edge);
    }
    optimizer.initializeOptimization();
    optimizer.optimize(10);
    optimizer.computeActiveErrors();
    const double error = optimizer.activeChi2();
    if (!std::isfinite(error) || error > 1e-8 || pose->estimate().translation().norm() > 1e-6)
        return 2;
    std::cout << "g2o pose backup and stereo optimization passed; chi2=" << error << '\n';
    return 0;
}
