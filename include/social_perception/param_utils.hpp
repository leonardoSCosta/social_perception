#ifndef SOCIAL_PERCEPTION__PARAM_UTILS_HPP_
#define SOCIAL_PERCEPTION__PARAM_UTILS_HPP_

#include <string>

#include "rcl_interfaces/msg/floating_point_range.hpp"
#include "rcl_interfaces/msg/integer_range.hpp"
#include "rcl_interfaces/msg/parameter_descriptor.hpp"
#include "rclcpp/node.hpp"

namespace social_perception
{

inline double declareDoubleParam(
  rclcpp::Node * node,
  const std::string & name,
  double default_val,
  const std::string & description,
  double min_val,
  double max_val,
  double step = 0.0,
  bool read_only = false)
{
  rcl_interfaces::msg::ParameterDescriptor desc;
  desc.description = description;
  desc.read_only = read_only;
  rcl_interfaces::msg::FloatingPointRange range;
  range.from_value = min_val;
  range.to_value = max_val;
  range.step = step;
  desc.floating_point_range.push_back(range);
  return node->declare_parameter<double>(name, default_val, desc);
}

inline int declareIntParam(
  rclcpp::Node * node,
  const std::string & name,
  int default_val,
  const std::string & description,
  int min_val,
  int max_val,
  int step = 1,
  bool read_only = false)
{
  rcl_interfaces::msg::ParameterDescriptor desc;
  desc.description = description;
  desc.read_only = read_only;
  rcl_interfaces::msg::IntegerRange range;
  range.from_value = min_val;
  range.to_value = max_val;
  range.step = step;
  desc.integer_range.push_back(range);
  return static_cast<int>(node->declare_parameter<int64_t>(
    name, static_cast<int64_t>(default_val), desc));
}

inline bool declareBoolParam(
  rclcpp::Node * node,
  const std::string & name,
  bool default_val,
  const std::string & description,
  bool read_only = false)
{
  rcl_interfaces::msg::ParameterDescriptor desc;
  desc.description = description;
  desc.read_only = read_only;
  return node->declare_parameter<bool>(name, default_val, desc);
}

inline std::string declareStringParam(
  rclcpp::Node * node,
  const std::string & name,
  const std::string & default_val,
  const std::string & description,
  const std::string & constraints = "",
  bool read_only = false)
{
  rcl_interfaces::msg::ParameterDescriptor desc;
  desc.description = description;
  desc.additional_constraints = constraints;
  desc.read_only = read_only;
  return node->declare_parameter<std::string>(name, default_val, desc);
}

}  // namespace social_perception

#endif  // SOCIAL_PERCEPTION__PARAM_UTILS_HPP_

