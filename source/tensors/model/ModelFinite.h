#pragma once
#include "config/enums/LogPolicy.h"
#include "config/enums/ModelType.h"
#include "config/enums/MpoCompress.h"
#include "config/enums/MposWithEdges.h"
#include "general/sfinae.h"
#include "math/float.h"
#include <any>
#include <array>
#include <complex>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unsupported/Eigen/CXX11/Tensor>
#include <vector>

template<typename Scalar> class MpoSite;
template<typename Scalar> class TensorsFinite;
template<typename Scalar> class ModelLocal;
enum class OptRitz;

template<typename Scalar>
class ModelFinite {
    private:
    using RealScalar                    = decltype(std::real(std::declval<Scalar>()));
    using ScalarHi                    = HigherPrecision<Scalar>;
    static constexpr bool debug_nbody   = false;
    static constexpr bool debug_cache   = false;
    static constexpr bool verbose_nbody = false;

    friend TensorsFinite<Scalar>;
    template<typename T>
    struct Cache {
        std::optional<std::vector<size_t>>                   cached_sites          = std::nullopt;
        std::optional<Eigen::Tensor<T, 4>>                   multisite_mpo         = std::nullopt;
        std::optional<Eigen::Tensor<T, 2>>                   multisite_ham         = std::nullopt;
        std::optional<Eigen::Tensor<T, 4>>                   multisite_mpo_squared = std::nullopt;
        std::optional<Eigen::Tensor<T, 2>>                   multisite_ham_squared = std::nullopt;
        std::unordered_map<std::string, Eigen::Tensor<T, 4>> multisite_mpo_temps; // Keeps previous results for reuse
        std::optional<std::vector<size_t>>                   multisite_mpo_ids         = std::nullopt;
        std::optional<std::vector<size_t>>                   multisite_mpo_squared_ids = std::nullopt;
    };

    using Caches = std::conditional_t<std::same_as<Scalar, ScalarHi>, std::tuple<Cache<Scalar>>,
                                      std::tuple<Cache<Scalar>, Cache<ScalarHi>>>;
    mutable Caches caches;
    template<typename T>
    Cache<T> &get_cache() const { return std::get<Cache<T>>(caches); }

    //    std::vector<Eigen::Tensor<cx64, 4>> get_compressed_mpos(std::vector<Eigen::Tensor<cx64, 4>> mpos);

    // void                                                     set_parity_projector(int sign, std::string_view axis);
    // [[nodiscard]] std::pair<int, std::string_view>           get_parity_projector() const;
    // [[nodiscard]] bool                                       has_parity_projector() const;

    public:
    std::vector<std::unique_ptr<MpoSite<Scalar>>> MPO; /*!< A list of stored Hamiltonian MPO tensors,indexed by chain position. */
    std::vector<size_t>                           active_sites;
    ModelType                                     model_type = ModelType::ising_tf_rf;

    public:
    ModelFinite();
    ModelFinite(ModelType model_type_, size_t model_size);
    ~ModelFinite();                                   // Read comment on implementation
    ModelFinite(ModelFinite &&other);                 // default move ctor
    ModelFinite &operator=(ModelFinite &&other);      // default move assign
    ModelFinite(const ModelFinite &other);            // copy ctor
    ModelFinite &operator=(const ModelFinite &other); // copy assign

    template<typename T>
    ModelFinite<T> cast() const {
        if constexpr(std::is_same_v<T, Scalar>)
            return *this;
        else {
            ModelFinite<T> m;
            m.MPO.reserve(this->MPO.size());
            for(const auto &other_mpo : this->MPO) m.MPO.emplace_back(other_mpo->template cast<T>());
            m.active_sites = this->active_sites;
            m.model_type   = this->model_type;
            return m;
        }
    }
    void                                                                     initialize(ModelType model_type_, size_t model_size);
    void                                                                     randomize();
    void                                                                     assert_validity() const;
    [[nodiscard]] size_t                                                     get_length() const;
    [[nodiscard]] bool                                                       is_real() const;
    [[nodiscard]] bool                                                       has_nan() const;
    [[nodiscard]] const MpoSite<Scalar>                                     &get_mpo(size_t pos) const;
    [[nodiscard]] MpoSite<Scalar>                                           &get_mpo(size_t pos);
    void                                                                     build_mpo();
    void                                                                     build_mpo_squared();
    void                                                                     compress_mpo();
    void                                                                     compress_mpo_squared();
    [[nodiscard]] std::vector<std::reference_wrapper<const MpoSite<Scalar>>> get_mpo(const std::vector<size_t> &sites) const;
    [[nodiscard]] std::vector<std::reference_wrapper<MpoSite<Scalar>>>       get_mpo(const std::vector<size_t> &sites);
    [[nodiscard]] std::vector<std::reference_wrapper<const MpoSite<Scalar>>> get_mpo_active() const;
    [[nodiscard]] std::vector<std::reference_wrapper<MpoSite<Scalar>>>       get_mpo_active();
    [[nodiscard]] std::vector<Eigen::Tensor<Scalar, 4>>     get_mpo_tensors(Scalar energy_shift_per_site = 0, MposWithEdges withEdges = MposWithEdges::ON,
                                                                            MpoCompress compress = MpoCompress::AUTO) const;
    [[nodiscard]] std::vector<Eigen::Tensor<ScalarHi, 4>> get_mpo_tensors_hi(Scalar energy_shift_per_site = 0, MposWithEdges withEdges = MposWithEdges::ON,
                                                                              MpoCompress compress = MpoCompress::AUTO) const;

    [[nodiscard]] std::vector<Eigen::Tensor<Scalar, 4>> get_mpo2_tensors(Scalar energy_shift_per_site = 0, MposWithEdges withEdges = MposWithEdges::ON,
                                                                         MpoCompress compress = MpoCompress::AUTO) const;

    [[nodiscard]] bool has_mpo() const;
    [[nodiscard]] bool has_mpo_squared() const;

    [[nodiscard]] bool   has_energy_shifted_mpo() const;
    [[nodiscard]] Scalar get_energy_shift_mpo() const;
    [[nodiscard]] Scalar get_energy_shift_mpo_per_site() const;

    void                                                     clear_mpo_squared();
    void                                                     set_energy_shift_mpo(Scalar energy_shift);
    void                                                     set_parity_shift_mpo(OptRitz, int sign, std::string_view axis);
    void                                                     set_parity_shift_mpo_squared(int sign, std::string_view axis);
    [[nodiscard]] std::tuple<OptRitz, int, std::string_view> get_parity_shift_mpo() const;
    [[nodiscard]] std::pair<int, std::string_view>           get_parity_shift_mpo_squared() const;
    [[nodiscard]] bool                                       has_parity_shifted_mpo() const;
    [[nodiscard]] bool                                       has_parity_shifted_mpo_squared() const;

    [[nodiscard]] bool                  has_compressed_mpo_squared() const;
    [[nodiscard]] std::vector<std::any> get_parameter(std::string_view fieldname);
    [[nodiscard]] double                get_energy_upper_bound() const;

    // For local operations
    ModelLocal<Scalar> get_local(const std::vector<size_t> &sites) const;
    ModelLocal<Scalar> get_local() const;

    // For multisite
    [[nodiscard]] std::array<long, 4> active_dimensions() const;
    [[nodiscard]] std::array<long, 4> active_dimensions_squared() const;

    /* clang-format off */
    template<typename T> [[nodiscard]] Eigen::Tensor<T, 4>   get_multisite_mpo(const std::vector<size_t> &sites, std::optional<std::vector<size_t>> nbody = std::nullopt, bool with_edgeL = false, bool with_edgeR = false) const;
    template<typename T> [[nodiscard]] Eigen::Tensor<T, 2>   get_multisite_ham(const std::vector<size_t> &sites, std::optional<std::vector<size_t>> nbody = std::nullopt) const;
    template<typename T> [[nodiscard]] const Eigen::Tensor<T, 4>   &get_multisite_mpo() const;
    template<typename T> [[nodiscard]] const Eigen::Tensor<T, 2>   &get_multisite_ham() const;

    [[nodiscard]] Eigen::Tensor<ScalarHi, 4>  get_multisite_mpo_t(const std::vector<size_t> &sites, std::optional<std::vector<size_t>> nbody = std::nullopt, bool with_edgeL = false, bool with_edgeR = false) const;
    [[nodiscard]] Eigen::Tensor<ScalarHi, 2>  get_multisite_ham_t(const std::vector<size_t> &sites, std::optional<std::vector<size_t>> nbody = std::nullopt) const;
    [[nodiscard]] const Eigen::Tensor<ScalarHi, 4> &get_multisite_mpo_t() const;
    [[nodiscard]] const Eigen::Tensor<ScalarHi, 2> &get_multisite_ham_t() const;

    template<typename T> [[nodiscard]] Eigen::Tensor<T, 4>        get_multisite_mpo_shifted_view(Scalar energy_per_site) const;
    template<typename T> [[nodiscard]] Eigen::Tensor<T, 4>        get_multisite_mpo_squared_shifted_view(Scalar energy_per_site) const;
    template<typename T> [[nodiscard]] Eigen::Tensor<T, 4>        get_multisite_mpo_squared(const std::vector<size_t> &sites, std::optional<std::vector<size_t>> nbody = std::nullopt) const;
    template<typename T> [[nodiscard]] Eigen::Tensor<T, 2>        get_multisite_ham_squared(const std::vector<size_t> &sites, std::optional<std::vector<size_t>> nbody = std::nullopt) const;
    template<typename T> [[nodiscard]] const Eigen::Tensor<T, 4> &get_multisite_mpo_squared() const;
    template<typename T> [[nodiscard]] const Eigen::Tensor<T, 2> &get_multisite_ham_squared() const;
    /* clang-format on */

    void clear_cache(LogPolicy logPolicy = LogPolicy::SILENT) const;
    void clear_cache_squared(LogPolicy logPolicy = LogPolicy::SILENT) const;

    [[nodiscard]] std::vector<size_t> get_active_ids() const;
    [[nodiscard]] std::vector<size_t> get_active_ids_sq() const;
};
