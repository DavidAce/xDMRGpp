#include "h5db.h"
#include "general/enums.h"
#include "general/prof.h"
#include "meld-io/h5dbg.h"
#include "meld-io/id.h"
#include "meld-io/logger.h"
#include "meld-io/meta.h"
#include "tid/tid.h"
#include <h5pp/h5pp.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace tools::h5db {

    std::unordered_map<std::string, FileId> loadFileDatabase(const h5pp::File &h5_tgt) {
        auto                                    t_scope = tid::tic_scope(__FUNCTION__);
        std::unordered_map<std::string, FileId> fileDatabase;
        if(h5_tgt.link(".db/files").exists()) {
            tools::logger::log->info("Loading database files");
            auto database = h5_tgt.table(".db/files").readRecords<std::vector<FileId>>();
            for(auto &item : database) fileDatabase[item.path] = item;
        }
        return fileDatabase;
    }

    std::unordered_map<std::string, InfoId<h5pp::TableInfo>> loadEnvDatabase(const h5pp::File &h5_tgt) {
        auto t_scope = tid::tic_scope(__FUNCTION__);
        std::unordered_map<std::string, InfoId<h5pp::TableInfo>> infoDataBase;
        auto dbGroups = h5_tgt.findGroups(".db", "/", -1, -1, true);
        for(const auto &dbGroup : dbGroups) {
            if(dbGroup.find("/.env/") == std::string::npos) continue;
            for(const auto &dbName : {"build", "exec", "git"}) {
                auto dbPath = h5pp::format("{}/{}", dbGroup, dbName);
                if(not h5_tgt.link(dbPath).exists()) continue;
                auto seedIdDb         = h5_tgt.table(dbPath).readRecords<std::vector<SeedId>>();
                auto infoKey          = h5_tgt.attribute(dbPath, "key").read<std::string>();
                auto infoPath         = h5_tgt.attribute(dbPath, "path").read<std::string>();
                infoDataBase[infoKey] = h5_tgt.table(infoPath).getInfo();
                auto &infoId = infoDataBase[infoKey];
                for(const auto &seedId : seedIdDb) infoId.insert(seedId.seed, seedId.index);
            }
        }
        return infoDataBase;
    }

    template<typename InfoType, typename KeyType>
    std::unordered_map<std::string, InfoId<InfoType>> loadDatabase(const h5pp::File &h5_tgt, const std::vector<KeyType> &keys) {
        auto t_scope = tid::tic_scope(__FUNCTION__);
        tools::logger::log->debug("Loading database for <{}>", sfinae::type_name<KeyType>());
        for(const auto &key : keys) {
            if constexpr(std::is_same_v<KeyType, ModelKey>)
                tools::logger::log->debug("-- {} {} {} {}", key.algo, key.model, key.name, key.key);
            else
                tools::logger::log->debug("-- {} {} {} {}", key.algo, key.state, key.name, key.key);
        }
        std::unordered_map<std::string, InfoId<InfoType>> infoDataBase;
        auto                                              dbGroups = h5_tgt.findGroups(".db", "/", -1, -1, true);
        auto                                              keywords = [](const KeyType &key) -> std::vector<std::string_view> {
            if constexpr(std::is_same_v<KeyType, ModelKey>)
                return {key.algo, key.model, KeyType::classtag};
            else if constexpr(std::is_same_v<KeyType, DsetKey>)
                return {key.algo, key.state};
            else
                return {key.algo, key.state, KeyType::classtag};
        };

        auto missing = [keys, keywords](const std::string &group) {
            // All keywords must be present in the current group for some key, otherwise it's missing
            for(const auto &key : keys) {
                if(text::match_patterns(group, keywords(key))) {
                    // All keywords were matched --> this key is not missing
                    //                    tools::logger::log->trace("Matched {} to {}", keywords(key), group);
                    return false;
                }
            }
            return true;
        };

        dbGroups.erase(std::remove_if(dbGroups.begin(), dbGroups.end(), missing), dbGroups.end());

        tools::logger::log->debug("Found {} databases for <{}>", dbGroups.size(), sfinae::type_name<KeyType>());

        for(auto &dbGroup : dbGroups) {
            // Find table databases
            tools::logger::log->trace("Scanning databases in {}", dbGroup);
            for(auto &key : keys) {
                std::vector<std::string> dbNames;
                tools::logger::log->trace("-- Searching for database [{}] in group: [{}]", key.name, dbGroup);
                dbNames = h5_tgt.findDatasets(key.name, dbGroup, -1, 0);
                if(dbNames.empty()) continue;
                if(dbNames.size() > 1) throw std::logic_error(h5pp::format("Found multiple seed databases: {}", dbNames));
                tools::logger::log->trace("-- Found databases: {}", dbNames);

                // Now we have to load our database, which itself is a table with fields [seed,index].
                // It also has a [key] attribute so that we can place it in our map, as well as a [path]
                // attribute to find the actual table
                auto dbPath = h5pp::format("{}/{}", dbGroup, dbNames.front());
                tools::logger::log->debug("Loading database {}", dbPath);
                auto seedIdDb = h5_tgt.table(dbPath).readRecords<std::vector<SeedId>>();
                auto infoKey  = h5_tgt.attribute(dbPath, "key").read<std::string>();
                auto infoPath = h5_tgt.attribute(dbPath, "path").read<std::string>();
                if constexpr(std::is_same_v<InfoType, h5pp::DsetInfo>)
                    infoDataBase[infoKey] = h5_tgt.dataset(infoPath).getInfo();
                else if constexpr(std::is_same_v<InfoType, h5pp::TableInfo>)
                    infoDataBase[infoKey] = h5_tgt.table(infoPath).getInfo();
                else if constexpr(std::is_same_v<InfoType, BufferedTableInfo>)
                    infoDataBase[infoKey] = h5_tgt.table(infoPath).getInfo();
                else
                    throw std::runtime_error(h5pp::format("Could not match InfoType: [{}]", sfinae::type_name<InfoType>()));
                auto &infoId = infoDataBase[infoKey];
                // We can now load the seed/index database it into the map
                for(auto &seedId : seedIdDb) infoId.insert(seedId.seed, seedId.index);
            }
        }

        return infoDataBase;
    }

    template std::unordered_map<std::string, InfoId<h5pp::DsetInfo>>    loadDatabase(const h5pp::File &h5_tgt, const std::vector<DsetKey> &keys);
    template std::unordered_map<std::string, InfoId<h5pp::TableInfo>>   loadDatabase(const h5pp::File &h5_tgt, const std::vector<TableKey> &keys);
    template std::unordered_map<std::string, InfoId<BufferedTableInfo>> loadDatabase(const h5pp::File &h5_tgt, const std::vector<CronoKey> &keys);
    template std::unordered_map<std::string, InfoId<BufferedTableInfo>> loadDatabase(const h5pp::File &h5_tgt, const std::vector<FesUpKey> &keys);
    template std::unordered_map<std::string, InfoId<BufferedTableInfo>> loadDatabase(const h5pp::File &h5_tgt, const std::vector<RbdsKey> &keys);
    template std::unordered_map<std::string, InfoId<BufferedTableInfo>> loadDatabase(const h5pp::File &h5_tgt, const std::vector<RtesKey> &keys);
    template std::unordered_map<std::string, InfoId<h5pp::TableInfo>>   loadDatabase(const h5pp::File &h5_tgt, const std::vector<ModelKey> &keys);

    void saveDatabase(h5pp::File &h5_tgt, const std::unordered_map<std::string, FileId> &fileIdDb) {
        auto t_scope = tid::tic_scope(__FUNCTION__);
        tools::logger::log->debug("Writing database: .db/files");
        if(not h5_tgt.link(".db/files").exists()) {
            H5T_FileId::register_table_type();
            h5_tgt.table(".db/files").create(H5T_FileId::h5_type, "File database", h5pp::TableCreateOptions{.dimsChunk = h5pp::Dims{1000}, .compression = 3});
        }
        std::vector<FileId> fileIdVec;
        for(auto &fileId : fileIdDb) { fileIdVec.emplace_back(fileId.second); }
        auto sorter = [](auto &lhs, auto &rhs) { return lhs.seed < rhs.seed; };
        std::sort(fileIdVec.begin(), fileIdVec.end(), sorter);
        h5_tgt.table(".db/files").writeRecords(fileIdVec);
    }

    template<typename InfoType>
    void saveDatabase(h5pp::File &h5_tgt, std::unordered_map<std::string, InfoId<InfoType>> &infoDb) {
        auto                           t_scope = tid::tic_scope(__FUNCTION__);
        {
            for(const auto &[infoKey, infoId] : infoDb) infoId.info.assertReadReady();
        }

        auto keepOpen = h5_tgt.getFileHandleToken();

        for(const auto &[infoKey, infoId] : infoDb) {
            if(not infoId.db_modified()) continue;
            std::vector<SeedId> seedIdxVec;
            for(const auto &[seed, index] : infoId.get_db()) { seedIdxVec.emplace_back(SeedId{seed, index}); }
            auto sorter = [](auto &lhs, auto &rhs) { return lhs.seed < rhs.seed; };
            std::sort(seedIdxVec.begin(), seedIdxVec.end(), sorter);
            h5pp::fs::path tgtPath;
            if constexpr(std::is_same_v<InfoType, h5pp::DsetInfo>)
                tgtPath = infoId.info.dsetPath.value();
            else if constexpr(std::is_same_v<InfoType, h5pp::TableInfo>)
                tgtPath = infoId.info.tablePath.value();
            else if constexpr(std::is_same_v<InfoType, BufferedTableInfo>)
                tgtPath = infoId.info.tablePath.value();
            else
                throw std::runtime_error(h5pp::format("Failed to identify InfoType: {}", sfinae::type_name<InfoType>()));
            std::string tgtDbPath = h5pp::format("{}/.db/{}", tgtPath.parent_path().string(), tgtPath.filename().string());
            tools::logger::log->debug("Saving database: {}", tgtDbPath);
            auto table = h5_tgt.table(tgtDbPath);
            if(not table.exists()) {
                H5T_SeedId::register_table_type();
                const h5pp::TableCreateOptions options{.dimsChunk = h5pp::Dims{1000}, .compression = 4};
                table.create(H5T_SeedId::h5_type, "Seed index database", options);
                table.attribute("key").write(infoKey);
                table.attribute("path").write(tgtPath.string());
            }
            if(not seedIdxVec.empty()) table.writeRecords(seedIdxVec);
        }
    }
    template void saveDatabase(h5pp::File &h5_tgt, std::unordered_map<std::string, InfoId<h5pp::DsetInfo>> &infoDb);
    template void saveDatabase(h5pp::File &h5_tgt, std::unordered_map<std::string, InfoId<h5pp::TableInfo>> &infoDb);
    template void saveDatabase(h5pp::File &h5_tgt, std::unordered_map<std::string, InfoId<BufferedTableInfo>> &infoDb);

    FileIdStatus getFileIdStatus(const std::unordered_map<std::string, FileId> &fileIdDb, const FileId &newFileId) {
        auto t_scope = tid::tic_scope(__FUNCTION__);

        // There can be a number of scenarios:
        // a) the entry does not exist in the database --> MISSING
        // b) the entry exists in the database and both seed and hash match --> copy index --> return UPTODATE
        // c) the entry exists in the database and the name matches but not the hash  --> copy index --> STALE
        const std::string filePath(newFileId.path);

        bool exists = fileIdDb.find(filePath) != fileIdDb.end();
        if(not exists) return FileIdStatus::MISSING;

        auto &oldFileId = fileIdDb.at(filePath);

        bool seedMatch = oldFileId.seed == newFileId.seed;
        bool hashMatch = oldFileId.hash == newFileId.hash;

        if(seedMatch and hashMatch)
            return FileIdStatus::UPTODATE;
        else if(seedMatch and not hashMatch)
            return FileIdStatus::STALE;
        else if(not seedMatch and hashMatch)
            throw std::logic_error(
                h5pp::format("Hash matches but not seeds! This should never happen\n Old entry {}\n New entry {}", oldFileId.string(), newFileId.string()));
        else
            throw std::runtime_error(
                h5pp::format("Hashes and seeds do not match. Something is wrong! \n Old entry {}\n New entry {}", oldFileId.string(), newFileId.string()));
    }
}
