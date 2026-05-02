/**
* This file is part of ORB-SLAM3
*
* Descriptor Configuration Header
* Defines which descriptor type is being used (BEBLID)
*/

#ifndef DESCRIPTOR_CONFIG_H
#define DESCRIPTOR_CONFIG_H

#include <string>

namespace ORB_SLAM3
{

/**
 * @brief Descriptor Configuration
 * 
 * This class provides information about the descriptor type used in the system.
 * Currently configured to use: BEBLID (256-bit binary descriptor)
 */
class DescriptorConfig
{
public:
    // Descriptor type identifier
    static constexpr const char* DESCRIPTOR_TYPE = "BEBLID";
    
    // Descriptor dimension (always 32 bytes = 256 bits for Hamming distance)
    static constexpr int DESCRIPTOR_COLS = 32;
    
    // Descriptor format
    static constexpr const char* DESCRIPTOR_FORMAT = "256-bit binary (Hamming distance)";
    
    // Matching thresholds optimized for BEBLID
    static constexpr int MATCHING_TH_HIGH = 48;   // Upper threshold for good matches
    static constexpr int MATCHING_TH_LOW = 25;    // Lower threshold for initial matching
    
    // Matcher ratio threshold (Lowe's ratio test)
    static constexpr float MATCHING_NN_RATIO = 0.6f;
    
    // Description
    static std::string GetDescription()
    {
        return std::string("Descriptor: ") + DESCRIPTOR_TYPE + 
               " (" + DESCRIPTOR_FORMAT + ")" +
               " | Thresholds: TH_HIGH=" + std::to_string(MATCHING_TH_HIGH) + 
               ", TH_LOW=" + std::to_string(MATCHING_TH_LOW);
    }
};

} // namespace ORB_SLAM3

#endif // DESCRIPTOR_CONFIG_H
